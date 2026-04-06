import {
  AutoProcessor,
  Gemma4ForConditionalGeneration,
  TextStreamer,
  env,
} from '@huggingface/transformers'

type ModelId = 'gemma-4-e2b' | 'gemma-4-e4b'

type IncomingMessage =
  | { type: 'load'; modelId: ModelId }
  | { type: 'rewrite'; modelId: ModelId; text: string; guidance: string }
  | { type: 'abort' }

type ModelConfig = {
  hfModelId: string
}

const MODELS: Record<ModelId, ModelConfig> = {
  'gemma-4-e2b': { hfModelId: 'onnx-community/gemma-4-E2B-it-ONNX' },
  'gemma-4-e4b': { hfModelId: 'onnx-community/gemma-4-E4B-it-ONNX' },
}

const SPECIAL_TOKENS = new Set([
  '<eos>', '<bos>', '<end_of_turn>', '<start_of_turn>',
  '<|turn>', '<turn|>', '<|think|>', '<|channel>', '<channel|>',
])

function stripSpecialTokens(text: string) {
  let result = text
  for (const token of SPECIAL_TOKENS) {
    result = result.split(token).join('')
  }
  return result
}

function buildRewritePrompt(text: string, guidance: string) {
  const systemPrompt = [
    'You are Sudowrite\'s rewrite assistant.',
    'Rewrite the provided text according to the user guidance.',
    'Preserve the original intent, POV, tense, and formatting unless the guidance asks you to change them.',
    'Return only the rewritten text. Do not explain your work.',
  ].join(' ')

  const effectiveGuidance = guidance.trim() || 'Improve clarity and flow while preserving voice and meaning.'

  return [
    `<|turn>system\n${systemPrompt}<turn|>`,
    `<|turn>user\nGuidance:\n${effectiveGuidance}\n\nText to rewrite:\n${text}<turn|>`,
    '<|turn>model\n',
  ].join('\n')
}

class GemmaRewriteEngine {
  private model: InstanceType<typeof Gemma4ForConditionalGeneration> | null = null
  private processor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>> | null = null
  private currentModelId: ModelId | null = null
  private abortController: AbortController | null = null
  private loadingPromise: Promise<void> | null = null

  async load(modelId: ModelId) {
    if (this.model && this.processor && this.currentModelId === modelId) {
      postMessage({ type: 'load-ready', modelId })
      return
    }

    if (this.loadingPromise) {
      await this.loadingPromise
      if (this.currentModelId === modelId) {
        postMessage({ type: 'load-ready', modelId })
        return
      }
    }

    this.loadingPromise = this.loadInternal(modelId)
    await this.loadingPromise
    this.loadingPromise = null
  }

  private async loadInternal(modelId: ModelId) {
    if (this.model && this.currentModelId !== modelId) {
      await this.model.dispose()
      this.model = null
      this.processor = null
      this.currentModelId = null
    }

    env.allowLocalModels = false
    env.useBrowserCache = true

    const progressByFile = new Map<string, number>()

    const progress_callback = (info: { status: string; file?: string; progress?: number }) => {
      if (info.status === 'progress' && info.file) {
        progressByFile.set(info.file, info.progress ?? 0)
        const values = [...progressByFile.values()]
        const progress = Math.round(values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1))
        postMessage({ type: 'load-progress', progress })
      }
    }

    try {
      const config = MODELS[modelId]
      const [model, processor] = await Promise.all([
        Gemma4ForConditionalGeneration.from_pretrained(config.hfModelId, {
          device: 'webgpu',
          dtype: 'q4f16',
          progress_callback,
        }),
        AutoProcessor.from_pretrained(config.hfModelId),
      ])

      this.model = model as InstanceType<typeof Gemma4ForConditionalGeneration>
      this.processor = processor
      this.currentModelId = modelId
      postMessage({ type: 'load-ready', modelId })
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      postMessage({ type: 'load-error', error: message })
      throw error
    }
  }

  abort() {
    this.abortController?.abort()
    this.abortController = null
  }

  async rewrite(modelId: ModelId, text: string, guidance: string) {
    await this.load(modelId)

    const model = this.model
    const processor = this.processor
    const tokenizer = processor?.tokenizer

    if (!model || !processor || !tokenizer) {
      throw new Error('Gemma failed to load.')
    }

    postMessage({ type: 'rewrite-start' })

    const prompt = buildRewritePrompt(text, guidance)
    const inputs = tokenizer(prompt, {
      add_special_tokens: false,
      return_tensor: 'pt',
    })

    let streamedText = ''
    const streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: false,
      callback_function: (chunk: string) => {
        const clean = stripSpecialTokens(chunk)
        if (!clean) return
        streamedText += clean
        postMessage({ type: 'rewrite-chunk', text: clean })
      },
    })

    this.abortController = new AbortController()

    try {
      await model.generate({
        ...inputs,
        max_new_tokens: 768,
        do_sample: false,
        streamer,
        abort_signal: this.abortController.signal,
      })
      postMessage({ type: 'rewrite-complete' })
      return streamedText
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        postMessage({ type: 'rewrite-complete' })
        return streamedText
      }
      const message = error instanceof Error ? error.message : String(error)
      postMessage({ type: 'rewrite-error', error: message })
      throw error
    } finally {
      this.abortController = null
    }
  }
}

const engine = new GemmaRewriteEngine()

self.onmessage = async (event: MessageEvent<IncomingMessage>) => {
  const message = event.data

  if (message.type === 'abort') {
    engine.abort()
    return
  }

  try {
    if (message.type === 'load') {
      await engine.load(message.modelId)
      return
    }

    if (message.type === 'rewrite') {
      await engine.rewrite(message.modelId, message.text, message.guidance)
    }
  } catch {
    // errors are already surfaced through structured worker messages
  }
}
