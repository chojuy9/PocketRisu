import { describe, expect, test, vi } from 'vitest'
import type { ModelPreset } from '../types'
import { loadBundledRegistry } from '../registry/loader'
import { resolveSnapshot } from '../registry/snapshot'
import {
    deriveVertexInteractionsEndpointUrl,
    isVertexDeferredPreset,
    parseInteractionsResponse,
    previewVertexDeferredRequest,
    sendVertexDeferredInteractionRequest,
    streamVertexDeferredInteractionRequest,
} from './googleInteractions'
import { previewGoogleChatRequest, sendGoogleChatRequest, streamGoogleChatRequest } from './googleGemini'
import { ModelPresetAdapterError } from './error'

function makeVertexDeferredPreset(userValues: Record<string, unknown> = {}): ModelPreset {
    const registry = loadBundledRegistry()
    const baseSnapshot = resolveSnapshot(registry, 'vertex-gemini-native:gemini-4-neon')
    // Use bearer auth in unit tests to bypass RSA JWT / OAuth token exchange
    // while keeping the real vertex-gemini endpoint and schema intact.
    const snapshot = {
        ...baseSnapshot,
        auth: { kind: 'bearer' as const, fields: [] },
    }
    return {
        id: 'test-vertex-deferred',
        name: 'Vertex Deferred Test',
        createdAt: 0,
        updatedAt: 0,
        profileSnapshot: snapshot,
        userValues: {
            projectId: 'my-gcp-project',
            location: 'global',
            sharedRequestType: 'deferred',
            ...userValues,
        },
    }
}

describe('Vertex AI Deferred tier (Interactions API)', () => {
    test('isVertexDeferredPreset detects deferred via userValues and ignores flex/priority/standard', () => {
        expect(isVertexDeferredPreset(makeVertexDeferredPreset({ sharedRequestType: 'deferred' }))).toBe(true)
        expect(isVertexDeferredPreset(makeVertexDeferredPreset({ sharedRequestType: 'flex' }))).toBe(false)
        expect(isVertexDeferredPreset(makeVertexDeferredPreset({ sharedRequestType: 'priority' }))).toBe(false)
        expect(isVertexDeferredPreset(makeVertexDeferredPreset({ sharedRequestType: '' }))).toBe(false)
    })

    test('deriveVertexInteractionsEndpointUrl maps global Vertex models URL to interactions and rejects regional', () => {
        expect(
            deriveVertexInteractionsEndpointUrl(
                'https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/publishers/google/models',
            ),
        ).toBe('https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/interactions')

        // Direct /interactions override (e.g. v1) is preserved
        expect(
            deriveVertexInteractionsEndpointUrl(
                'https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/interactions',
            ),
        ).toBe('https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/interactions')

        // Regional endpoint fails fast with invalid-request
        expect(() =>
            deriveVertexInteractionsEndpointUrl(
                'https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1/publishers/google/models',
            ),
        ).toThrow(ModelPresetAdapterError)
    })

    test('previewGoogleChatRequest routes deferred presets to Interactions API payload with multimodal and config translation', async () => {
        const preset = makeVertexDeferredPreset({
            maxOutputTokens: 4096,
            thinkingLevel: 'medium',
            includeThoughts: true,
            responseMimeType: 'application/json',
        })
        const prepared = await previewGoogleChatRequest(
            preset,
            {
                messages: [
                    { role: 'system', content: 'You are Angela.' },
                    {
                        role: 'user',
                        content: 'Listen and look.',
                        images: [{ kind: 'image', base64: 'IMG_B64', mime: 'image/png' }],
                        audios: [{ kind: 'audio', base64: 'AUD_B64', mime: 'audio/mpeg' }],
                    },
                ],
                tools: [
                    {
                        name: 'lookup',
                        description: 'Look up a value',
                        parameters: { type: 'object', properties: { q: { type: 'string' } } },
                    },
                ],
            },
            { apiKey: 'ya29.test-token' },
        )

        expect(prepared.method).toBe('POST')
        expect(prepared.url).toBe('https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global/interactions')
        expect(prepared.headers.Authorization).toBe('Bearer ya29.test-token')
        expect(prepared.headers['Api-Revision']).toBe('2026-05-20')
        expect(prepared.headers['X-Vertex-AI-LLM-Shared-Request-Type']).toBeUndefined()
        expect(prepared.headers['X-Vertex-AI-LLM-Request-Type']).toBeUndefined()

        expect(prepared.body.model).toBe('gemini-4-neon')
        expect(prepared.body.service_tier).toBe('deferred')
        expect(prepared.body.background).toBe(true)
        expect(prepared.body.store).toBe(true)
        expect(prepared.body.system_instruction).toBe('You are Angela.')
        expect(prepared.body.response_format).toEqual([{ type: 'text', mime_type: 'application/json' }])
        expect(prepared.body.generation_config).toEqual({
            max_output_tokens: 4096,
            thinking_level: 'medium',
            thinking_summaries: 'auto',
        })
        expect(prepared.body.input).toEqual([
            {
                type: 'user_input',
                content: [
                    { type: 'text', text: 'Listen and look.' },
                    { type: 'image', data: 'IMG_B64', mime_type: 'image/png' },
                    { type: 'audio', data: 'AUD_B64', mime_type: 'audio/mpeg' },
                ],
            },
        ])
        expect(prepared.body.tools).toEqual([
            {
                type: 'function',
                name: 'lookup',
                description: 'Look up a value',
                parameters: { type: 'object', properties: { q: { type: 'string' } } },
            },
        ])
        // generateContent-only keys must be stripped
        expect(prepared.body.contents).toBeUndefined()
        expect(prepared.body.generationConfig).toBeUndefined()
    })

    test('sendVertexDeferredInteractionRequest submits POST and polls GET until completed', async () => {
        const preset = makeVertexDeferredPreset()
        const fetchMock = vi.fn()
            .mockResolvedValueOnce(
                new Response(
                    JSON.stringify({
                        id: 'inter_123',
                        status: 'queued',
                        service_tier: 'deferred',
                    }),
                    { status: 200, headers: { 'content-type': 'application/json' } },
                ),
            )
            .mockResolvedValueOnce(
                new Response(
                    JSON.stringify({
                        id: 'inter_123',
                        status: 'in_progress',
                    }),
                    { status: 200, headers: { 'content-type': 'application/json' } },
                ),
            )
            .mockResolvedValueOnce(
                new Response(
                    JSON.stringify({
                        id: 'inter_123',
                        status: 'completed',
                        outputs: [
                            { type: 'thought', signature: 'sig-1', summary: [{ type: 'text', text: 'thinking...' }] },
                            { type: 'text', text: 'Hello from deferred tier!' },
                        ],
                        usage: {
                            total_input_tokens: 120,
                            total_output_tokens: 45,
                            total_tokens: 165,
                            total_cached_tokens: 30,
                        },
                    }),
                    { status: 200, headers: { 'content-type': 'application/json' } },
                ),
            )

        const result = await sendVertexDeferredInteractionRequest(
            preset,
            {
                messages: [{ role: 'user', content: 'Hi' }],
                fetchImpl: fetchMock as unknown as typeof fetch,
            },
            { apiKey: 'ya29.test' },
            { initialDelayMs: 0, maxDelayMs: 0 },
        )

        expect(fetchMock).toHaveBeenCalledTimes(3)
        expect(fetchMock.mock.calls[0][0]).toBe(
            'https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global/interactions',
        )
        expect(fetchMock.mock.calls[0][1]?.method).toBe('POST')
        expect(fetchMock.mock.calls[1][0]).toBe(
            'https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global/interactions/inter_123',
        )
        expect(fetchMock.mock.calls[1][1]?.method).toBe('GET')
        expect(result.text).toBe('Hello from deferred tier!')
        expect(result.reasoning).toEqual([{ text: 'thinking...', signature: 'sig-1' }])
        expect(result.finishReason).toBe('STOP')
        expect(result.usage).toEqual({
            promptTokens: 120,
            completionTokens: 45,
            totalTokens: 165,
            cachedTokens: 30,
        })
    })

    test('sendGoogleChatRequest and streamGoogleChatRequest dispatch deferred presets seamlessly', async () => {
        const preset = makeVertexDeferredPreset()
        const makeCompletedFetch = () =>
            vi.fn().mockResolvedValue(
                new Response(
                    JSON.stringify({
                        id: 'inter_fast',
                        status: 'completed',
                        outputs: [{ type: 'text', text: 'Done immediately' }],
                    }),
                    { status: 200, headers: { 'content-type': 'application/json' } },
                ),
            )

        const direct = await sendGoogleChatRequest(
            preset,
            { messages: [{ role: 'user', content: 'Ping' }], fetchImpl: makeCompletedFetch() as unknown as typeof fetch },
            { apiKey: 'ya29.test' },
        )
        expect(direct.text).toBe('Done immediately')

        const chunks = []
        for await (const delta of streamGoogleChatRequest(
            preset,
            { messages: [{ role: 'user', content: 'Ping' }], fetchImpl: makeCompletedFetch() as unknown as typeof fetch },
            { apiKey: 'ya29.test' },
        )) {
            chunks.push(delta)
        }
        expect(chunks).toHaveLength(1)
        expect(chunks[0].textDelta).toBe('Done immediately')
    })

    test('retries transient 5xx poll errors and surfaces failed interaction status', async () => {
        const preset = makeVertexDeferredPreset()
        const fetchMock = vi.fn()
            .mockResolvedValueOnce(
                new Response(JSON.stringify({ id: 'inter_err', status: 'queued' }), { status: 200 }),
            )
            .mockResolvedValueOnce(new Response('Temporary unavailable', { status: 503 }))
            .mockResolvedValueOnce(
                new Response(
                    JSON.stringify({
                        id: 'inter_err',
                        status: 'failed',
                        error: { message: 'Quota exceeded' },
                    }),
                    { status: 200 },
                ),
            )

        await expect(
            sendVertexDeferredInteractionRequest(
                preset,
                { messages: [{ role: 'user', content: 'Hi' }], fetchImpl: fetchMock as unknown as typeof fetch },
                { apiKey: 'ya29.test' },
                { initialDelayMs: 0, maxDelayMs: 0 },
            ),
        ).rejects.toThrow(/Quota exceeded/u)
        expect(fetchMock).toHaveBeenCalledTimes(3)
    })

    test('abortSignal cancels polling and sends best-effort :cancel request', async () => {
        const preset = makeVertexDeferredPreset()
        const controller = new AbortController()
        const fetchMock = vi.fn()
            .mockResolvedValueOnce(
                new Response(JSON.stringify({ id: 'inter_abort', status: 'queued' }), { status: 200 }),
            )
            .mockResolvedValueOnce(new Response('{}', { status: 200 }))

        const promise = sendVertexDeferredInteractionRequest(
            preset,
            {
                messages: [{ role: 'user', content: 'Hi' }],
                fetchImpl: fetchMock as unknown as typeof fetch,
                abortSignal: controller.signal,
            },
            { apiKey: 'ya29.test' },
            { initialDelayMs: 5000, maxDelayMs: 5000 },
        )

        // Allow initial POST to settle before aborting
        await new Promise((r) => setTimeout(r, 10))
        controller.abort()

        await expect(promise).rejects.toMatchObject({ kind: 'aborted' })
        expect(fetchMock).toHaveBeenCalledTimes(2)
        expect(fetchMock.mock.calls[1][0]).toBe(
            'https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global/interactions/inter_abort/cancel',
        )
        expect(fetchMock.mock.calls[1][1]?.method).toBe('POST')
    })

    test('parseInteractionsResponse supports both outputs[] and steps[] formats plus function calls', () => {
        const fromSteps = parseInteractionsResponse({
            id: 'inter_steps',
            status: 'requires_action',
            steps: [
                { type: 'user_input', content: [{ type: 'text', text: 'hi' }] },
                {
                    type: 'thought',
                    signature: 'sig-2',
                    summary: [{ type: 'text', text: 'plan' }],
                },
                {
                    type: 'model_output',
                    content: [{ type: 'text', text: 'Calling tool...' }],
                },
                {
                    type: 'function_call',
                    id: 'call_1',
                    name: 'search',
                    arguments: { q: 'test' },
                },
            ],
            usage: { total_input_tokens: 10, total_output_tokens: 20, total_tokens: 30 },
        })

        expect(fromSteps.text).toBe('Calling tool...')
        expect(fromSteps.reasoning).toEqual([{ text: 'plan', signature: 'sig-2' }])
        expect(fromSteps.toolCalls).toEqual([{ id: 'call_1', name: 'search', arguments: '{"q":"test"}' }])
        expect(fromSteps.finishReason).toBe('TOOL_CALLS')
        expect(fromSteps.usage).toEqual({ promptTokens: 10, completionTokens: 20, totalTokens: 30 })
    })

    test('previewVertexDeferredRequest preserves regional validation error', async () => {
        const regional = makeVertexDeferredPreset({ location: 'us-central1' })
        await expect(
            previewVertexDeferredRequest(
                regional,
                { messages: [{ role: 'user', content: 'Hi' }] },
                { apiKey: 'ya29.test' },
            ),
        ).rejects.toThrow(/global/u)
    })

    test('streamVertexDeferredInteractionRequest yields reasoningDelta when present', async () => {
        const preset = makeVertexDeferredPreset()
        const fetchMock = vi.fn().mockResolvedValue(
            new Response(
                JSON.stringify({
                    id: 'inter_reason',
                    status: 'completed',
                    outputs: [
                        { type: 'thought', summary: 'step 1' },
                        { type: 'text', text: 'Answer' },
                    ],
                }),
                { status: 200 },
            ),
        )
        const deltas = []
        for await (const d of streamVertexDeferredInteractionRequest(
            preset,
            { messages: [{ role: 'user', content: 'Q' }], fetchImpl: fetchMock as unknown as typeof fetch },
            { apiKey: 'ya29.test' },
            { initialDelayMs: 0, maxDelayMs: 0 },
        )) {
            deltas.push(d)
        }
        expect(deltas).toHaveLength(1)
        expect(deltas[0].reasoningDelta).toBe('step 1')
        expect(deltas[0].textDelta).toBe('Answer')
    })
})
