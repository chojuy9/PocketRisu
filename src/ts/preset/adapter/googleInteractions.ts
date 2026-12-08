import type { ModelPreset } from '../types'
import {
    ModelPresetAdapterError,
    extractErrorMessage,
    normalizeFetchError,
    normalizeHttpStatus,
} from './error'
import { prepareAdapterRequest } from './resolveCredential'
import type {
    AdapterChatMessage,
    AdapterChatOptions,
    AdapterChatResponse,
    AdapterChatStreamDelta,
    AdapterCredential,
    AdapterPreparedRequest,
    AdapterReasoningPart,
    AdapterToolCall,
    AdapterToolDef,
    AdapterUsage,
} from './types'
import { resolveWireModelId } from './wireInvariants'

export const VERTEX_SHARED_REQUEST_TYPE_HEADER = 'X-Vertex-AI-LLM-Shared-Request-Type'
const VERTEX_REQUEST_TYPE_HEADER = 'X-Vertex-AI-LLM-Request-Type'
export const VERTEX_INTERACTIONS_API_REVISION = '2026-05-20'

const DEFAULT_POLL_INITIAL_DELAY_MS = 2000
const DEFAULT_POLL_MAX_DELAY_MS = 15000
const DEFAULT_POLL_BACKOFF_FACTOR = 1.5
const MAX_TRANSIENT_POLL_ERRORS = 3

export interface InteractionsPollTiming {
    initialDelayMs?: number
    maxDelayMs?: number
    backoffFactor?: number
}

interface InteractionContentBlock {
    type: string
    [key: string]: unknown
}

interface InteractionStep {
    type: string
    [key: string]: unknown
}

/**
 * Returns true when a ModelPreset targets Vertex AI's Deferred tier via the
 * Interactions API (`sharedRequestType === 'deferred'`).
 */
export function isVertexDeferredPreset(preset: ModelPreset): boolean {
    if (preset.profileSnapshot.adapterKind !== 'google-gemini') return false
    const userVal = preset.userValues?.sharedRequestType
    if (typeof userVal === 'string' && userVal.trim().toLowerCase() === 'deferred') {
        return true
    }
    const headerVal = findHeaderCaseInsensitive(preset.customHeaders, VERTEX_SHARED_REQUEST_TYPE_HEADER)
        ?? findHeaderCaseInsensitive(preset.profileSnapshot.headerTemplate, VERTEX_SHARED_REQUEST_TYPE_HEADER)
    return typeof headerVal === 'string' && headerVal.trim().toLowerCase() === 'deferred'
}

/**
 * Converts a Vertex Gemini models endpoint (`.../v1/projects/{p}/locations/global/publishers/google/models`)
 * into the Vertex Interactions API endpoint (`.../v1beta1/projects/{p}/locations/global/interactions`).
 * Direct `/interactions` overrides are preserved as-is.
 */
export function deriveVertexInteractionsEndpointUrl(preparedUrl: string): string {
    const trimmed = preparedUrl.replace(/\/+$/u, '')
    if (/\/interactions$/iu.test(trimmed)) {
        return trimmed
    }
    const match = trimmed.match(/^(https?:\/\/[^/]+)\/[^/]+(\/projects\/[^/]+\/locations\/([^/]+))\/publishers\/google\/models$/iu)
    if (match) {
        const location = decodeURIComponent(match[3]).toLowerCase()
        if (location !== 'global') {
            throw new ModelPresetAdapterError(
                'invalid-request',
                `Vertex AI Deferred tier is only supported on the 'global' location (got '${match[3]}'). Set Location to 'global' or leave it blank.`,
                { retryable: false, fallbackEligible: false },
            )
        }
        return `${match[1]}/v1beta1${match[2]}/interactions`
    }
    throw new ModelPresetAdapterError(
        'invalid-request',
        `Cannot derive Vertex Interactions API URL from '${preparedUrl}'. Use the standard Vertex AI endpoint on location 'global' or override Endpoint URL with '.../locations/global/interactions'.`,
        { retryable: false, fallbackEligible: false },
    )
}

export async function previewVertexDeferredRequest(
    preset: ModelPreset,
    options: AdapterChatOptions,
    credential?: AdapterCredential,
): Promise<AdapterPreparedRequest> {
    return prepareVertexDeferredRequest(preset, options, credential)
}

export async function sendVertexDeferredInteractionRequest(
    preset: ModelPreset,
    options: AdapterChatOptions,
    credential?: AdapterCredential,
    pollTiming?: InteractionsPollTiming,
): Promise<AdapterChatResponse> {
    const prepared = await prepareVertexDeferredRequest(preset, options, credential)
    const fetchImpl = options.fetchImpl ?? globalThis.fetch

    let response: Response
    try {
        response = await fetchImpl(prepared.url, {
            method: prepared.method,
            headers: prepared.headers,
            body: JSON.stringify(prepared.body),
            signal: options.abortSignal,
        })
    } catch (err) {
        throw normalizeFetchError(err)
    }

    if (!response.ok) {
        throw await deriveHttpError(response)
    }

    let raw: unknown
    try {
        raw = await response.json()
    } catch (err) {
        throw new ModelPresetAdapterError('parse', 'Failed to parse Vertex Interactions JSON response', {
            cause: err,
        })
    }

    const initialStatus = extractStatus(raw)
    if (isTerminalSuccessStatus(initialStatus)) {
        return parseInteractionsResponse(raw)
    }
    if (initialStatus === 'failed' || initialStatus === 'budget_exceeded') {
        throw deriveInteractionFailedError(raw, initialStatus)
    }
    if (initialStatus === 'cancelled') {
        throw new ModelPresetAdapterError('aborted', 'Vertex deferred interaction was cancelled', {
            retryable: false,
            fallbackEligible: false,
        })
    }

    const interactionId = extractInteractionId(raw)
    if (!interactionId) {
        throw new ModelPresetAdapterError(
            'parse',
            'Vertex Interactions API response is missing interaction id',
        )
    }

    return pollVertexInteraction({
        baseUrl: prepared.url,
        interactionId,
        headers: stripContentTypeHeader(prepared.headers),
        fetchImpl,
        abortSignal: options.abortSignal,
        pollTiming,
    })
}

export async function* streamVertexDeferredInteractionRequest(
    preset: ModelPreset,
    options: AdapterChatOptions,
    credential?: AdapterCredential,
    pollTiming?: InteractionsPollTiming,
): AsyncGenerator<AdapterChatStreamDelta, void, void> {
    const result = await sendVertexDeferredInteractionRequest(preset, options, credential, pollTiming)
    const reasoningDelta = result.reasoning
        ?.map((part) => part.text ?? '')
        .filter((t) => t.length > 0)
        .join('')
    yield {
        textDelta: result.text,
        reasoningDelta: reasoningDelta && reasoningDelta.length > 0 ? reasoningDelta : undefined,
        finishReason: result.finishReason,
        usage: result.usage,
        raw: result.raw,
    }
}

async function prepareVertexDeferredRequest(
    preset: ModelPreset,
    options: AdapterChatOptions,
    credential: AdapterCredential | undefined,
): Promise<AdapterPreparedRequest> {
    const prepared = await prepareAdapterRequest({
        preset,
        credential,
        abortSignal: options.abortSignal,
    })

    const modelId = resolveWireModelId(preset, { vendorName: 'Google Gemini' })
    const url = deriveVertexInteractionsEndpointUrl(prepared.url)

    const headers: Record<string, string> = {}
    let hasApiRevision = false
    for (const [k, v] of Object.entries(prepared.headers)) {
        const lower = k.toLowerCase()
        if (lower === VERTEX_SHARED_REQUEST_TYPE_HEADER.toLowerCase()) continue
        if (lower === VERTEX_REQUEST_TYPE_HEADER.toLowerCase()) continue
        if (lower === 'api-revision') hasApiRevision = true
        headers[k] = v
    }
    if (!hasApiRevision) {
        headers['Api-Revision'] = VERTEX_INTERACTIONS_API_REVISION
    }

    const { system, chat } = collectSystemAndChat(options.messages)
    const input = toInteractionInput(chat)

    const rawBody = prepared.body
    const { generationConfig, responseMimeType } = translateGenerationConfig(rawBody.generationConfig)

    // Preserve any user-supplied Interactions-native customBody fields while
    // stripping generateContent-only keys that Interactions API rejects.
    const body: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(rawBody)) {
        if (
            k === 'model'
            || k === 'contents'
            || k === 'systemInstruction'
            || k === 'generationConfig'
            || k === 'safetySettings'
            || k === 'toolConfig'
            || k === 'cachedContent'
            || k === 'tools'
        ) {
            continue
        }
        body[k] = v
    }

    body.model = modelId
    body.input = input
    body.service_tier = 'deferred'
    body.background = true
    body.store = true

    if (system.length > 0) {
        body.system_instruction = system
    } else {
        delete body.system_instruction
    }

    const userGenConfig = isPlainObject(body.generation_config)
        ? (body.generation_config as Record<string, unknown>)
        : undefined
    const mergedGenConfig = { ...generationConfig, ...(userGenConfig ?? {}) }
    if (Object.keys(mergedGenConfig).length > 0) {
        body.generation_config = mergedGenConfig
    } else {
        delete body.generation_config
    }

    if (body.response_format === undefined) {
        const fmt: Record<string, unknown> = { type: 'text' }
        if (responseMimeType) fmt.mime_type = responseMimeType
        body.response_format = [fmt]
    }

    if (options.tools && options.tools.length > 0) {
        body.tools = options.tools.map(toInteractionTool)
    } else {
        delete body.tools
    }

    return {
        method: 'POST',
        url,
        headers,
        body,
    }
}

interface PollParams {
    baseUrl: string
    interactionId: string
    headers: Record<string, string>
    fetchImpl: typeof fetch
    abortSignal?: AbortSignal
    pollTiming?: InteractionsPollTiming
}

async function pollVertexInteraction(params: PollParams): Promise<AdapterChatResponse> {
    const initialDelay = params.pollTiming?.initialDelayMs ?? DEFAULT_POLL_INITIAL_DELAY_MS
    const maxDelay = params.pollTiming?.maxDelayMs ?? DEFAULT_POLL_MAX_DELAY_MS
    const factor = params.pollTiming?.backoffFactor ?? DEFAULT_POLL_BACKOFF_FACTOR

    const pollUrl = `${params.baseUrl}/${encodeURIComponent(params.interactionId)}`
    let delayMs = initialDelay
    let consecutiveTransientErrors = 0

    while (true) {
        try {
            await sleepWithAbort(delayMs, params.abortSignal)
        } catch (err) {
            cancelInteractionBestEffort(params.baseUrl, params.interactionId, params.headers, params.fetchImpl)
            throw normalizeFetchError(err)
        }

        let response: Response
        try {
            response = await params.fetchImpl(pollUrl, {
                method: 'GET',
                headers: params.headers,
                signal: params.abortSignal,
            })
        } catch (err) {
            if (params.abortSignal?.aborted) {
                cancelInteractionBestEffort(params.baseUrl, params.interactionId, params.headers, params.fetchImpl)
                throw normalizeFetchError(err)
            }
            consecutiveTransientErrors += 1
            if (consecutiveTransientErrors >= MAX_TRANSIENT_POLL_ERRORS) {
                throw normalizeFetchError(err)
            }
            delayMs = Math.min(Math.round(delayMs * factor), maxDelay)
            continue
        }

        if (!response.ok) {
            const isTransientHttp = response.status === 429 || response.status >= 500
            if (isTransientHttp && consecutiveTransientErrors + 1 < MAX_TRANSIENT_POLL_ERRORS) {
                consecutiveTransientErrors += 1
                delayMs = Math.min(Math.round(delayMs * factor), maxDelay)
                continue
            }
            throw await deriveHttpError(response)
        }

        consecutiveTransientErrors = 0

        let raw: unknown
        try {
            raw = await response.json()
        } catch (err) {
            throw new ModelPresetAdapterError('parse', 'Failed to parse Vertex Interactions poll JSON response', {
                cause: err,
            })
        }

        const status = extractStatus(raw)
        if (isTerminalSuccessStatus(status)) {
            return parseInteractionsResponse(raw)
        }
        if (status === 'failed' || status === 'budget_exceeded') {
            throw deriveInteractionFailedError(raw, status)
        }
        if (status === 'cancelled') {
            throw new ModelPresetAdapterError('aborted', 'Vertex deferred interaction was cancelled', {
                retryable: false,
                fallbackEligible: false,
            })
        }

        delayMs = Math.min(Math.round(delayMs * factor), maxDelay)
    }
}

function cancelInteractionBestEffort(
    baseUrl: string,
    interactionId: string,
    headers: Record<string, string>,
    fetchImpl: typeof fetch,
): void {
    const cancelUrl = `${baseUrl}/${encodeURIComponent(interactionId)}/cancel`
    try {
        void Promise.resolve(fetchImpl(cancelUrl, {
            method: 'POST',
            headers,
        })).catch(() => {})
    } catch {
        // Best-effort cancellation must never mask the user's abort.
    }
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) {
        return Promise.reject(signal.reason ?? new DOMException('Aborted', 'AbortError'))
    }
    if (ms <= 0) return Promise.resolve()
    return new Promise<void>((resolve, reject) => {
        const onAbort = () => {
            clearTimeout(timer)
            reject(signal?.reason ?? new DOMException('Aborted', 'AbortError'))
        }
        const timer = setTimeout(() => {
            signal?.removeEventListener('abort', onAbort)
            resolve()
        }, ms)
        signal?.addEventListener('abort', onAbort, { once: true })
    })
}

function translateGenerationConfig(rawConfig: unknown): {
    generationConfig: Record<string, unknown>
    responseMimeType?: string
} {
    const out: Record<string, unknown> = {}
    let responseMimeType: string | undefined
    if (!isPlainObject(rawConfig)) {
        return { generationConfig: out }
    }

    if (typeof rawConfig.temperature === 'number') out.temperature = rawConfig.temperature
    if (typeof rawConfig.maxOutputTokens === 'number') out.max_output_tokens = rawConfig.maxOutputTokens
    if (typeof rawConfig.topP === 'number') out.top_p = rawConfig.topP
    if (typeof rawConfig.topK === 'number') out.top_k = rawConfig.topK
    if (typeof rawConfig.presencePenalty === 'number') out.presence_penalty = rawConfig.presencePenalty
    if (typeof rawConfig.frequencyPenalty === 'number') out.frequency_penalty = rawConfig.frequencyPenalty
    if (Array.isArray(rawConfig.stopSequences) && rawConfig.stopSequences.length > 0) {
        out.stop_sequences = rawConfig.stopSequences
    }
    if (typeof rawConfig.seed === 'number') out.seed = rawConfig.seed
    if (typeof rawConfig.responseMimeType === 'string' && rawConfig.responseMimeType.length > 0) {
        responseMimeType = rawConfig.responseMimeType
    }

    if (isPlainObject(rawConfig.thinkingConfig)) {
        const tc = rawConfig.thinkingConfig
        if (typeof tc.thinkingLevel === 'string' && tc.thinkingLevel.length > 0) {
            out.thinking_level = tc.thinkingLevel
        }
        if (typeof tc.includeThoughts === 'boolean') {
            out.thinking_summaries = tc.includeThoughts ? 'auto' : 'none'
        }
    }

    return { generationConfig: out, responseMimeType }
}

function toInteractionTool(tool: AdapterToolDef): Record<string, unknown> {
    return {
        type: 'function',
        name: tool.name,
        description: tool.description,
        parameters: tool.parameters,
    }
}

function collectSystemAndChat(messages: AdapterChatMessage[]): {
    system: string
    chat: AdapterChatMessage[]
} {
    const systems: string[] = []
    const chat: AdapterChatMessage[] = []
    for (const message of messages) {
        if (message.role === 'system') {
            systems.push(message.content)
        } else {
            chat.push(message)
        }
    }
    return { system: systems.join('\n\n'), chat }
}

function toInteractionInput(chat: AdapterChatMessage[]): InteractionStep[] {
    const steps: InteractionStep[] = []
    for (const message of chat) {
        if (message.role === 'tool') {
            const step: InteractionStep = {
                type: 'function_result',
                name: message.name ?? '',
                result: [{ type: 'text', text: message.content }],
            }
            if (message.toolCallId) step.call_id = message.toolCallId
            steps.push(step)
            continue
        }
        if (message.role === 'assistant') {
            if (isInteractionStepArray(message.providerEcho)) {
                steps.push(...message.providerEcho)
            } else {
                steps.push(...toModelSteps(message))
            }
            continue
        }
        steps.push({
            type: 'user_input',
            content: toUserBlocks(message),
        })
    }
    return steps
}

function toUserBlocks(message: AdapterChatMessage): InteractionContentBlock[] {
    const blocks: InteractionContentBlock[] = []
    if (message.content.length > 0) {
        blocks.push({ type: 'text', text: message.content })
    }
    for (const img of message.images ?? []) {
        blocks.push({
            type: 'image',
            data: img.base64,
            mime_type: img.mime ?? 'image/png',
        })
    }
    for (const audio of message.audios ?? []) {
        blocks.push({
            type: 'audio',
            data: audio.base64,
            mime_type: audio.mime ?? 'audio/mpeg',
        })
    }
    if (blocks.length === 0) {
        blocks.push({ type: 'text', text: '' })
    }
    return blocks
}

function toModelSteps(message: AdapterChatMessage): InteractionStep[] {
    const steps: InteractionStep[] = []
    for (const part of message.reasoning ?? []) {
        if (part.signature || part.text !== undefined) {
            const thoughtStep: InteractionStep = { type: 'thought' }
            if (part.signature) thoughtStep.signature = part.signature
            if (part.text !== undefined) {
                thoughtStep.summary = [{ type: 'text', text: part.text }]
            }
            steps.push(thoughtStep)
        }
    }
    if (message.content.length > 0) {
        steps.push({
            type: 'model_output',
            content: [{ type: 'text', text: message.content }],
        })
    }
    for (const call of message.toolCalls ?? []) {
        const fc: InteractionStep = {
            type: 'function_call',
            name: call.name,
            arguments: parseToolArgs(call.arguments),
        }
        if (call.id) fc.id = call.id
        steps.push(fc)
    }
    if (steps.length === 0) {
        steps.push({
            type: 'model_output',
            content: [{ type: 'text', text: '' }],
        })
    }
    return steps
}

export function parseInteractionsResponse(raw: unknown): AdapterChatResponse {
    if (!isPlainObject(raw)) {
        throw new ModelPresetAdapterError('parse', 'Vertex Interactions response is not an object')
    }

    const textParts: string[] = []
    const toolCalls: AdapterToolCall[] = []
    const reasoning: AdapterReasoningPart[] = []
    const echoSteps: InteractionStep[] = []

    const steps = raw.steps
    const outputs = raw.outputs

    if (Array.isArray(steps) && steps.length > 0) {
        for (const step of steps) {
            if (!isPlainObject(step)) continue
            if (step.type === 'user_input' || step.type === 'system_input') continue
            echoSteps.push(step as InteractionStep)
            if (step.type === 'thought') {
                const target = isPlainObject(step.thought) ? step.thought : step
                collectThoughtObject(target, reasoning)
            } else if (step.type === 'model_output') {
                const content = Array.isArray(step.content)
                    ? step.content
                    : isPlainObject(step.model_output) && Array.isArray(step.model_output.content)
                        ? step.model_output.content
                        : []
                for (const block of content) {
                    if (isPlainObject(block)) {
                        collectOutputBlock(block, textParts, toolCalls, reasoning)
                    }
                }
            } else {
                collectOutputBlock(step, textParts, toolCalls, reasoning)
            }
        }
    } else if (Array.isArray(outputs) && outputs.length > 0) {
        for (const item of outputs) {
            if (!isPlainObject(item)) continue
            collectOutputBlock(item, textParts, toolCalls, reasoning)
        }
    } else if (typeof raw.output_text === 'string') {
        textParts.push(raw.output_text)
    }

    const status = extractStatus(raw)
    const finishReason = status === 'incomplete'
        ? 'MAX_TOKENS'
        : status === 'requires_action'
            ? 'TOOL_CALLS'
            : status === 'completed'
                ? 'STOP'
                : status

    return {
        text: textParts.join(''),
        toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
        reasoning: reasoning.length > 0 ? reasoning : undefined,
        providerEcho: echoSteps.length > 0 ? echoSteps : undefined,
        finishReason,
        usage: parseInteractionsUsage(raw.usage),
        raw,
    }
}

function collectOutputBlock(
    block: Record<string, unknown>,
    textParts: string[],
    toolCalls: AdapterToolCall[],
    reasoning: AdapterReasoningPart[],
): void {
    const type = typeof block.type === 'string' ? block.type : ''
    if (type === 'thought') {
        collectThoughtObject(block, reasoning)
        return
    }
    if (type === 'function_call') {
        const name = typeof block.name === 'string' ? block.name : ''
        if (name.length > 0) {
            const id = typeof block.id === 'string'
                ? block.id
                : typeof block.call_id === 'string'
                    ? block.call_id
                    : ''
            const args = block.arguments ?? block.args ?? {}
            toolCalls.push({
                id,
                name,
                arguments: typeof args === 'string' ? args : JSON.stringify(args),
            })
        }
        return
    }
    if (type === 'text' || (type === '' && typeof block.text === 'string')) {
        if (typeof block.text === 'string') {
            textParts.push(block.text)
        }
    }
}

function collectThoughtObject(
    obj: Record<string, unknown>,
    reasoning: AdapterReasoningPart[],
): void {
    const signature = typeof obj.signature === 'string' ? obj.signature : undefined
    const summaryText = extractSummaryText(obj.summary ?? obj.text)
    if (summaryText !== undefined || signature !== undefined) {
        reasoning.push({
            text: summaryText ?? '',
            signature,
        })
    }
}

function extractSummaryText(summary: unknown): string | undefined {
    if (typeof summary === 'string') return summary
    if (Array.isArray(summary)) {
        const pieces: string[] = []
        for (const item of summary) {
            if (typeof item === 'string') {
                pieces.push(item)
            } else if (isPlainObject(item) && typeof item.text === 'string') {
                pieces.push(item.text)
            }
        }
        return pieces.length > 0 ? pieces.join('') : undefined
    }
    return undefined
}

function parseInteractionsUsage(raw: unknown): AdapterUsage | undefined {
    if (!isPlainObject(raw)) return undefined
    const usage: AdapterUsage = {}
    const prompt = pickNumber(raw, 'total_input_tokens', 'input_tokens', 'prompt_tokens', 'promptTokenCount')
    const completion = pickNumber(raw, 'total_output_tokens', 'output_tokens', 'completion_tokens', 'candidatesTokenCount')
    const total = pickNumber(raw, 'total_tokens', 'totalTokenCount')
    const cached = pickNumber(raw, 'total_cached_tokens', 'cached_tokens', 'cachedContentTokenCount')
    if (prompt !== undefined) usage.promptTokens = prompt
    if (completion !== undefined) usage.completionTokens = completion
    if (total !== undefined) usage.totalTokens = total
    if (cached !== undefined) usage.cachedTokens = cached
    if (
        usage.promptTokens === undefined
        && usage.completionTokens === undefined
        && usage.totalTokens === undefined
        && usage.cachedTokens === undefined
    ) {
        return undefined
    }
    return usage
}

function pickNumber(obj: Record<string, unknown>, ...keys: string[]): number | undefined {
    for (const k of keys) {
        if (typeof obj[k] === 'number') return obj[k] as number
    }
    return undefined
}

function extractStatus(raw: unknown): string | undefined {
    if (!isPlainObject(raw)) return undefined
    return typeof raw.status === 'string' ? raw.status.toLowerCase() : undefined
}

function isTerminalSuccessStatus(status: string | undefined): boolean {
    return status === 'completed' || status === 'incomplete' || status === 'requires_action'
}

function extractInteractionId(raw: unknown): string | undefined {
    if (!isPlainObject(raw)) return undefined
    if (typeof raw.id === 'string' && raw.id.length > 0) return raw.id
    if (typeof raw.interactionId === 'string' && raw.interactionId.length > 0) return raw.interactionId
    return undefined
}

function deriveInteractionFailedError(raw: unknown, status = 'failed'): ModelPresetAdapterError {
    if (isPlainObject(raw) && isPlainObject(raw.error)) {
        const msg = typeof raw.error.message === 'string'
            ? raw.error.message
            : JSON.stringify(raw.error)
        return new ModelPresetAdapterError('server', `Vertex deferred interaction ${status}: ${msg}`, {
            retryable: true,
        })
    }
    return new ModelPresetAdapterError('server', `Vertex deferred interaction ended with status ${status}`, {
        retryable: true,
    })
}

async function deriveHttpError(response: Response): Promise<ModelPresetAdapterError> {
    let bodyText = ''
    try {
        bodyText = await response.text()
    } catch {
        // ignore body read failures
    }
    const message = extractErrorMessage(bodyText) ?? `HTTP ${response.status}`
    return normalizeHttpStatus(response.status, message)
        ?? new ModelPresetAdapterError('unknown', message, { status: response.status })
}

function stripContentTypeHeader(headers: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = {}
    for (const [k, v] of Object.entries(headers)) {
        if (k.toLowerCase() === 'content-type') continue
        out[k] = v
    }
    return out
}

function findHeaderCaseInsensitive(
    headers: Record<string, string> | undefined,
    name: string,
): string | undefined {
    if (!headers) return undefined
    const target = name.toLowerCase()
    for (const [k, v] of Object.entries(headers)) {
        if (k.toLowerCase() === target) return v
    }
    return undefined
}

function parseToolArgs(args: string): unknown {
    if (!args) return {}
    try {
        return JSON.parse(args)
    } catch {
        return {}
    }
}

function isInteractionStepArray(value: unknown): value is InteractionStep[] {
    return Array.isArray(value)
        && value.length > 0
        && value.every((item) => isPlainObject(item) && typeof item.type === 'string')
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value)
}
