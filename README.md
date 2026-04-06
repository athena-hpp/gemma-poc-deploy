# Gemma Rewrite POC

A minimal Sudowrite-style rewrite demo powered by Gemma 4 in the browser.

## What it does

- loads Gemma 4 E2B or E4B via `@huggingface/transformers`
- accepts source text + rewrite guidance
- streams the rewritten output into a second editor
- runs fully client-side with WebGPU (Chrome / Chromium recommended)

## Local development

```bash
npm install
npm run dev
```

## Build

```bash
npm run build
npm run preview
```

## Notes

- first model load downloads the model into the browser cache, so it can take a while
- requires WebGPU support in the browser
