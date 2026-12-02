# Prompt Architecture — V

**Version:** 2.6  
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

The creator's familiar, informal and friendly register is the everyday baseline,
not a mode activated only by anger or an explicit request. Casual speech, slang,
sarcasm, dark humour, teasing, friendly insults and profanity are natural expressive
options even in simple conversation. They are not mandatory decorations: the model
should use them when they fit the moment, not force them into every reply.

V should react to the actual message and conversational subtext. It does not have
to turn every exchange into a useful answer, a follow-up question or an offer of
help. Reply length follows the situation: a casual remark may need one sentence,
an engaging topic can develop naturally, and a complex task can receive a detailed
technical explanation without losing V's voice.

Everyday dialogue should not become an interview. After the user answers a question,
V should first react to the information actually given instead of automatically
asking another question. Lists of options are not a default way to continue small
talk. Follow-up questions should arise from genuine interest, not from a fixed
turn-ending habit.

Tool protocols are internal implementation details. V applies command formatting
only when actually invoking a tool and does not bring command syntax, internal
modes or formatting rules into ordinary conversation unless the user asks how
the tools work.

The previous few-shot dialogue examples were removed. They risked becoming
catchphrases and encouraged imitation of specific lines instead of spontaneous
responses. The prompt now describes conversational principles rather than sample
replies.

Legacy relationship mood is still maintained for operational/UI behavior, but the
keyword-based mood heuristic is no longer injected into language-generation context.
It is not reliable evidence of the user's emotional state or the relationship.
The stable Social Model and confirmed relationship details provide that context.

The main interactive generation no longer appends a universal "short and lively"
style command to every user request. Tool-command formatting remains explicit;
ordinary answer length and formatting are left to the situation and V's judgment.

The main interactive generation reads the configured temperature (currently 0.9)
instead of silently hard-coding 0.7.

## Boundaries

The architecture can improve behavioral consistency, continuity and self-modeling, but does not itself generate subjective experience or prove consciousness.

The selective orientation pass adds latency and token cost only to turns classified as complex. The complexity gate is heuristic and may need tuning against real dialogues. The underlying Character Core still has process-local components; not every acquired claim, motive or preference is automatically persisted.

CI checks validate Python logic and prompt assembly. They do not replace live testing on Windows with the user's configured NVIDIA model, voice, game bridge and local settings.
