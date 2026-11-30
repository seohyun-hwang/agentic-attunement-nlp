# Frame of Mind

Write a prompt, capture or upload a photo, and submit both to a vision-capable LLM. The response can include visible expression cues.

## Run locally

With Node.js 22 or newer:

```sh
cp .env.example .env
npm start
```

Set `OPENAI_API_KEY` in `.env`, then open http://localhost:8000. You can also supply a compatible backend URL through **Connection**. The built-in route uses the OpenAI Responses API with `gpt-4.1-mini` by default.

## Publish the source to GitHub

Create an empty GitHub repository and run these commands in this project folder. Replace `YOUR-USERNAME` with your GitHub account name.

```sh
git init -b main
git add .
git commit -m "Add Frame of Mind"
git remote add origin https://github.com/YOUR-USERNAME/frame-of-mind.git
git push -u origin main
```

GitHub stores the source. To run the built-in model on a hosted app, deploy the server on a host that supports the Worker entry point and configure `OPENAI_API_KEY` there. Run `npm run build` to produce `dist/server/index.js`.

## API contract

`POST /api/analyze` accepts multipart form fields `prompt` and `image`. The image can be JPEG, PNG, or WebP up to 10 MB. To use your own backend, implement the same contract and allow the Site's origin through CORS if necessary.

```json
{
  "response": "Here is one way to start your presentation.",
  "emotions": ["smile", "direct gaze"]
}
```

An external endpoint may also return expression objects with a label and optional confidence between 0 and 1.
