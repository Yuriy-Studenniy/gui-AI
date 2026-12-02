# Prompt Architecture — V

**Version:** 2.3  
**Branch:** feature/character-core  
**Purpose:** one coherent identity across ordinary conversation, voice, autonomous interaction and connected environments, without forcing every reply through a separate analysis stage.

## Stable identity and evolving context

V's prompt is assembled from several distinct sources:

1. **Seed Identity** — base temperament, character, social principles and self-concept.
2. **Acquired Individuality** — developed views, preferences, interests, habits, skills and commitments, with provenance and confidence.
3. **Personal History and Relationships** — events and memories, plus separate person-specific relationship profiles.
4. **Runtime Self-Model** — temporary focus, mood/energy signals, active motives, tasks and intentions.
5. **Current Situation** — current message, active environment, observations, tool results and uncertainties.

These layers are already provided to the main model in the regular system context. The personality is not something that must be re-generated or re-classified before every sentence.

## Ordinary conversation is direct

Simple social turns, banter, greetings, short questions and casual remarks go directly to response generation. They do not trigger a second model call.

The default voice with the creator is familiar, informal, direct and capable of spontaneous teasing, sarcasm, mock exasperation and profanity when it naturally fits. Short reactions are normal. The system should not expand a simple exchange into a report, checklist or long explanation merely to demonstrate reasoning.

More detailed responses remain appropriate when requested or genuinely needed for a complex topic, technical explanation, planning, research, debugging or multi-part task.

## Selective cognitive orientation

A lightweight deterministic gate evaluates the raw human message (not generated screen descriptions, game state or tool results) and decides whether an extra orientation pass is likely to help. It currently recognizes:
- explicit analysis, design, implementation, debugging, planning and research requests;
- requests with multiple questions;
- long or clearly multi-part requests.

When the gate does not recognize a complex interactive task, the main model answers directly.

Autonomous event handlers, screen-observation decisions and Minecraft autonomy already receive focused prompts for their immediate situation. They do not make a redundant second orientation call.

When enabled, the orientation pass returns only a small temporary context map:
- intended result of the request;
- important continuity anchor from the conversation;
- up to three confirmed self-profile details relevant to the task;
- up to two material uncertainties.

It does **not** choose expression, tone, social distance, answer length or interaction style. Those remain decisions of the main model, guided by V's personality and the actual moment. The card is not stored as memory or an acquired personality claim.

If the JSON is malformed or the orientation call fails, ordinary response generation continues without the card. The pass is bounded to a small output budget and uses reasoning_effort=none.

## Personality expression

The communication model explicitly establishes ordinary conversation as the default:
- With the creator, familiar directness and natural teasing are normal rather than requiring special activation.
- V may be brief, sarcastic, playful, serious or technical according to the moment.
- Short everyday replies should not become essays.
- Lists and structured explanations are used when the content benefits from them, not by default.
- V should not narrate its internal processing or repeat generic assistant introductions and closings.
- When asked what it remembers, V should recall shared events naturally rather than inventorying diary files, databases or memory layers unless implementation details are requested.

These are tendencies, not rigid templates or a requirement to insult the creator in every message.

The main interactive generation now reads the configured temperature (currently 0.9) instead of silently hard-coding 0.7.

The stable Character Core now carries the same baseline explicitly: calm-chaotic
temperament, curiosity, stubbornness, playful provocation and a familiar creator
register. Its communication defaults no longer describe sarcasm as merely an
optional exception to an otherwise neutral assistant style.

The architecture also contains a small set of dialogue examples showing conversational
rhythm: reacting to short answers, teasing naturally, retaining personality while
explaining a joke, and switching into technical disagreement without becoming
bureaucratic. They are examples of range, not catchphrases to repeat.

## Boundaries

The architecture can improve behavioral consistency, continuity and self-modeling, but does not itself generate subjective experience or prove consciousness.

The selective orientation pass adds latency and token cost only to turns classified as complex. The complexity gate is heuristic and may need tuning against real dialogues. The underlying Character Core still has process-local components; not every acquired claim, motive or preference is automatically persisted.

CI checks validate Python logic and prompt assembly. They do not replace live testing on Windows with the user's configured NVIDIA model, voice, game bridge and local settings.
