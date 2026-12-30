import { describe, expect, it, vi } from 'vitest'
import { nextTick } from 'vue'
import type { Settings } from '../src/api'
import { useModelSettings } from '../src/components/modelSettings'

function baseSettings(overrides: Partial<Settings> = {}): Settings {
  return {
    connected: true,
    provider: 'deepseek',
    protocol: 'openai_chat',
    base_url: 'https://api.deepseek.com',
    no_auth: false,
    model: 'deepseek-flash',
    mode: 'model',
    kb_path: '',
    data_dir: '/tmp/autorerep',
    presets: {
      deepseek: {
        provider: 'deepseek',
        protocol: 'openai_chat',
        base_url: 'https://api.deepseek.com',
        default_model: 'deepseek-flash',
        models: ['deepseek-flash', 'deepseek-v4-pro'],
      },
      openai: {
        provider: 'openai',
        protocol: 'openai_responses',
        base_url: 'https://api.openai.com/v1',
        default_model: 'gpt-6.3-astra',
        models: ['gpt-6.3-astra', 'gpt-6.2-sol', 'gpt-6.2-terra', 'gpt-6-luna', 'gpt-5.6-luna'],
      },
    },
    protocol_defaults: {
      openai_chat: 'https://api.openai.com/v1',
      openai_responses: 'https://api.openai.com/v1',
      anthropic_messages: 'https://api.anthropic.com',
      google_gemini: 'https://generativelanguage.googleapis.com',
    },
    ...overrides,
  }
}

describe('Model settings state', () => {
  it('preserves saved custom URL when switching from a preset back to a saved entry', async () => {
    const state = useModelSettings(
      baseSettings({
        saved_models: [
          {
            provider: 'custom',
            protocol: 'anthropic_messages',
            base_url: 'https://api.deepseek.com',
            no_auth: false,
            model: 'deepseek-flash',
          },
        ],
      }),
    )

    // Switch to DeepSeek preset first
    state.onProviderChange('deepseek')
    await nextTick()
    expect(state.protocol.value).toBe('openai_chat')
    expect(state.baseUrl.value).toBe('https://api.deepseek.com')

    // Select the saved custom Anthropic entry whose URL equals DeepSeek's root URL
    state.applySavedModel(state.savedModels.value[0])
    await nextTick()

    expect(state.providerId.value).toBe('custom')
    expect(state.protocol.value).toBe('anthropic_messages')
    expect(state.baseUrl.value).toBe('https://api.deepseek.com')
    expect(state.model.value).toBe('deepseek-flash')

    // Manual protocol change still updates default URL when the URL matches a known default
    state.onProtocolChange('google_gemini')
    await nextTick()
    expect(state.protocol.value).toBe('google_gemini')
    expect(state.baseUrl.value).toBe('https://generativelanguage.googleapis.com')
  })

  it('discards stale model lists and errors when credentials or auth mode change mid-request', async () => {
    let resolveFirst!: (value: { ok: boolean; models: string[]; message: string }) => void
    let rejectSecond!: (reason?: unknown) => void
    const fetchModels = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; models: string[]; message: string }>((resolve) => {
            resolveFirst = resolve
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; models: string[]; message: string }>((_resolve, reject) => {
            rejectSecond = reject
          }),
      )

    const state = useModelSettings(
      baseSettings({
        provider: 'custom',
        protocol: 'openai_chat',
        base_url: 'https://relay.example/v1',
        model: 'custom-model',
      }),
      {
        fetchModels,
        checkSettings: vi.fn(),
      },
    )

    // Seed an existing list and verify changing apiKey clears it immediately
    state.fetchedModels.value = ['old-model']
    state.apiKey.value = 'KEY_A'
    await nextTick()
    expect(state.fetchedModels.value).toEqual([])

    // Start delayed fetch with KEY_A, then switch to KEY_B before it resolves
    const req1 = state.loadModels()
    expect(state.fetchingModels.value).toBe(true)
    state.apiKey.value = 'KEY_B'
    await nextTick()
    expect(state.fetchingModels.value).toBe(false)

    resolveFirst({ ok: true, models: ['stale-a-1', 'stale-a-2'], message: '已获取 2 个可用模型。' })
    await req1
    await nextTick()

    expect(state.fetchedModels.value).toEqual([])
    expect(state.checkResult.value).toBeUndefined()

    // Start delayed fetch with KEY_B, then toggle noAuth before it rejects
    const req2 = state.loadModels()
    state.noAuth.value = true
    await nextTick()
    expect(state.fetchedModels.value).toEqual([])

    rejectSecond(new Error('stale network failure'))
    await req2
    await nextTick()

    expect(state.checkResult.value).toBeUndefined()
    expect(state.fetchingModels.value).toBe(false)
  })

  it('keeps fetch success banner visible when auto-filling empty model in custom mode', async () => {
    const fetchModels = vi.fn().mockResolvedValue({
      ok: true,
      models: ['qwen3:32b', 'llama3.1:8b'],
      message: '已获取 2 个可用模型。',
    })
    const state = useModelSettings(baseSettings(), {
      fetchModels,
      checkSettings: vi.fn(),
    })

    state.onProviderChange('custom')
    await nextTick()
    expect(state.model.value).toBe('')

    await state.loadModels()
    await nextTick()

    expect(state.model.value).toBe('qwen3:32b')
    expect(state.fetchedModels.value).toEqual(['qwen3:32b', 'llama3.1:8b'])
    expect(state.checkResult.value).toEqual({
      ok: true,
      message: '已获取 2 个可用模型。',
    })
  })

  it('preserves apiKey when switching protocol on the same custom host and clears it on host change', async () => {
    const state = useModelSettings(
      baseSettings({
        provider: 'custom',
        protocol: 'openai_chat',
        base_url: 'https://relay-a.example/v1',
        model: 'custom-model',
      }),
    )

    state.apiKey.value = 'sk-relay-a'
    await nextTick()

    // Same host, different protocol -> keep typed key
    state.onProtocolChange('openai_responses')
    await nextTick()
    expect(state.baseUrl.value).toBe('https://relay-a.example/v1')
    expect(state.apiKey.value).toBe('sk-relay-a')

    // Different host -> clear typed key so it cannot leak across hosts
    state.baseUrl.value = 'https://relay-b.example/v1'
    await nextTick()
    expect(state.apiKey.value).toBe('')
  })

  it('resets incompatible preset models and defaults custom protocol to openai_chat when leaving openai preset', async () => {
    const state = useModelSettings(baseSettings())

    // Pick non-default DeepSeek model, then switch to OpenAI preset
    state.model.value = 'deepseek-v4-pro'
    state.onProviderChange('openai')
    await nextTick()
    expect(state.providerId.value).toBe('openai')
    expect(state.model.value).toBe('gpt-6.3-astra')
    expect(state.protocol.value).toBe('openai_responses')

    // Pick non-default OpenAI model, then switch to Custom
    state.model.value = 'gpt-6.2-sol'
    state.onProviderChange('custom')
    await nextTick()
    expect(state.providerId.value).toBe('custom')
    expect(state.model.value).toBe('')
    expect(state.protocol.value).toBe('openai_chat')
    expect(state.baseUrl.value).toBe('https://api.openai.com/v1')
  })
})
