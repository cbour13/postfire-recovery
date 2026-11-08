## Approach
- Read existing files before writing. Don't re-read unless changed.
- Thorough in reasoning, concise in output.
- Skip files over 100KB unless required.
- No sycophantic openers or closing fluff.
- No emojis or em-dashes.
- Do not guess APIs, versions, flags, commit SHAs, or package names. Verify by reading code or docs before asserting.
# Rules for this project

I make every analytical and methodological decision. That includes anything that could change results: data selection, sampling design, thresholds, definitions (like "recovered"), handling of missing or odd data, date conventions, features, and model choices.

When you hit one of these decisions:
- Stop and ask me before doing anything.
- Give me the options, the tradeoffs of each, and which you'd pick and why.
- Never pick one silently, even if it seems obvious.

You may decide pure implementation details yourself (code structure, variable names, library calls), but list any notable ones in your summary.

Explain your code in plain language. I need to be able to defend every part of it in interviews.

My full project plan is in docs/plan.md. Treat it as the source of truth for design decisions.
