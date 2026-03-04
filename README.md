# Regres.ai JavaScript SDK

JavaScript/TypeScript SDK for [Regres.ai](https://regres.ai) spot auditing. Samples production AI inputs/outputs and sends them for accuracy monitoring and review.

## Install

```bash
npm install @regresai/sdk
```

## Usage

```typescript
import { RegresAI } from '@regresai/sdk';

const client = new RegresAI({
  apiKey: process.env.REGRESAI_API_KEY,
  projectId: process.env.REGRESAI_PROJECT_ID,
  sampleRate: 0.10,
});

await client.record({
  input: { query: 'What is the weather?' },
  output: { answer: 'Sunny, 72F' },
  modelVersion: 'gpt-4o',
});

// On shutdown
await client.close();
```

## Sampling Strategies

- **random** (default) — uniform probability sampling
- **confidence** — samples low-confidence outputs more frequently
- **stratified** — proportional sampling across field-based strata
- **composite** — combines confidence + stratified

## License

MIT
