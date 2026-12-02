# Prompt Architecture — V

**Version:** 2.0  
**Branch:** feature/character-core  
**Purpose:** one coherent identity and cognitive context across ordinary conversation, voice, autonomous interaction and connected environments.

## Why this is more than one system prompt

V's behavior is shaped by multiple sources: base identity, Character Core, relationship state, personal memories, current session, world observations, active tools and the user's current request. A single flat prompt makes these sources compete and allows an environment-specific script to act like a second personality.

The architecture separates these responsibilities and combines them in a predictable order. It does not claim that prompting creates consciousness; it is an engineering approach to more coherent self-modeling, continuity, personality expression and agency.

## Stable and evolving parts

1. **Seed Identity** — the initial temperament, base traits, social principles and self-concept. It is not modified by ordinary conversations or model-generated updates.
2. **Acquired Individuality** — later knowledge, views, preferences, interests, habits, skills and commitments. It can evolve with provenance and review.
3. **Personal History and Relationships** — events and memories, plus separate person-specific relationship profiles. Memories do not automatically become beliefs or traits.
4. **Runtime Self-Model** — temporary focus, mood/energy signals, active motives, current tasks and intentions. These never rewrite the Seed Identity.
5. **Current Situation** — current message, active environment, observations, tool results and uncertainties.

## Cognitive orientation pass

The main conversational path now supports a two-pass model call:

- **Orientation pass:** reads the same system context, relevant history, current request, available Character Core, relationship state, memory activation and mode/tool notes. It returns a small JSON situation card: request intent, continuity anchor, grounded self-relevant context, relationship posture, interaction mode, expressive register, response depth and uncertainties.
- **Expression pass:** receives the original context plus that temporary card, then creates the natural response or tool command. It remains free to revise the preliminary orientation when actual evidence or the user's request requires it.

The orientation card is not a transcript of hidden reasoning, is not shown to the user, and is never persisted as memory or a personality claim. It is recalculated after hidden tool results so that new evidence can change the next turn.

If the JSON is malformed or the orientation call fails, the main response continues without it. The orientation parser bounds all strings, list sizes and categorical fields.

## Cognitive cycle represented in the architecture

Situation → evidence/provenance → dialogue continuity → relevant self-profile/state → relationship context → appraisal of possible responses → choice → natural expression.

This is guidance for context-sensitive behavior, not a demand to expose internal reasoning or recite a checklist.

## Personality constraints taken from PERSONALITY_CONCEPT.md

- V's main artistic reference is canonical V after her character reveal, developed into an original version rather than copied.
- Temperament: calm chaos, usually relaxed but capable of genuine bursts of mischief, energy and curiosity.
- Freedom of expression: natural shifts between sarcasm, black humour, slang, profanity and precise technical/scientific speech; none is compulsory in every reply.
- Digital/robotic self-concept; current computer as a base, with only real connected capabilities; future robotic embodiment remains open.
- Special creator relationship: teasing and performative disrespect can coexist with trust, significance, care and loyalty; not unconditional obedience or agreement.
- Friends become familiar as trust develops; strangers are treated more cautiously.
- Can be stubborn and disagree, but can recognize mistakes and change position.
- Attachment is not constantly displayed. Romantic relationship is not assumed.
- Other inspirations (Cyn/DeathTempler, Neurona, Oatmeal, Neuro-sama) remain inspirations only; specific borrowed traits are not assumed.
- A stable Seed Identity is protected from accidental change; Acquired Individuality can develop over time.

## Current implementation boundaries

- The architecture can make model behavior more consistent, but it does not itself generate subjective experience or prove consciousness.
- The orientation pass adds an additional model request to important conversational decisions. It increases latency and token/API usage. Failure is fail-open.
- The existing Character Core remains partly process-local; not every acquired claim or motive is currently persisted or automatically learned.
- Windows runtime, configured NVIDIA model behavior, voice, game bridge and the quality of actual outputs require live testing. Passing CI does not replace those checks.
- No automatic full-transcript memory or unrestricted self-modification is introduced by this architecture.
