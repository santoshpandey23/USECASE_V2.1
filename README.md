# HR Goal Copilot — Hybrid Render Package

This version is closer to the earlier, nicer conversational feel, but still keeps local goal memory for reliability.

## What changed
- Gemini handles the visible chat response
- Goal draft memory is maintained locally and silently
- No visible fallback note is shown in the main chat
- If Gemini fails, the app uses a polished local response
- Error details are hidden inside the Debug details panel

## Deploy
1. Replace all files in your project folder with this package
2. Push to GitHub
3. In Render, set:
   - GEMINI_API_KEY
   - GEMINI_MODEL=gemini-2.5-flash
4. Deploy
