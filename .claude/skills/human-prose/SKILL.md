---
name: human-prose
description: Write direct, concrete technical prose that sounds like a working physicist or engineer and avoids recognizable LLM writing habits. Distilled from blader/humanizer, kimhons/humanize, and petergyang/no-ai-slop.
---

# Human Prose Skill

## Core Rules
1. **Lead with concrete facts, not throat-clearing.** Cut openings like "In today's rapidly evolving landscape..." or "In the realm of computational astrophysics...". Start with the physical question or number.
2. **Ban AI cliché words.** Never use: *delve, tapestry, testament, pivotal, vibrant, groundbreaking, unleash, elevate, cutting-edge, seamlessly, landscape, beacon, underscore, game-changer, revolutionize, foster, intricate, realm, embark, harness, leverage (as hype), paradigm shift, holistic, synergy, empower*.
3. **Cut negative-parallelism crutches.** Avoid "It's not just X — it's Y", "Not only does it X, but it also Y", and "X isn't a bug — it's a feature." State what the thing actually is in plain words.
4. **Control punctuation and rhythm.** Mix short, direct sentences with longer explanatory ones. Keep em-dashes sparse (at most one per short paragraph, prefer commas or periods). Avoid forced rule-of-three adjective lists.
5. **Be honest about limits and failures.** Real scientists say what broke, where error bars stay wide, and where a simpler baseline won or came close.
6. **Verify automatically.** Run `python scripts/check_prose.py` before finishing any documentation edit.
