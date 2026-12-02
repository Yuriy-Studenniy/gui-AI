# V Prompt Architecture

**Version:** 3.1  
**Branch:** `feature/character-core`

## Language separation

The identity and behavioural constitution remains in English. A compact Russian-language layer now sits beside it and governs only language understanding and expression:

- Identity, relationships, autonomy, continuity and core conversational behaviour: English.
- Russian language layer: idiomatic phrasing, context-sensitive handling of typos and accidental code-switching, and natural self-correction.
- Tool operations: concise English reference.
- User messages, assistant history, memories and retrieved facts: original language; Russian is not translated.
- User-facing responses: Russian by default, unless another language is explicitly requested.

The Russian layer does not define a second persona, impose a new tone or prescribe profanity. It addresses failure modes seen in live dialogue: inventing meanings for malformed words, overreacting to stray foreign tokens, and defending an awkward phrase as an intentional joke. It encourages interpreting the surrounding meaning first, clarifying only when ambiguity matters, and correcting an actual wording mistake without a long explanation.

This is still a testable hypothesis. Prompt structure and unit tests cannot establish that the model's Russian will sound natural in live conversation.

## Compact identity core

The rendered English identity sections remain compact; the new Russian language layer adds a short, focused block rather than translating or duplicating the full constitution. The earlier 23,200-character figure was the size of the Python source file, not the text sent to the model. The main operational base prompt fell from approximately 1,960 to 670 characters, and the tool reference from approximately 4,890 to 2,010 characters. Excluding variable memories and conversation history, this cuts the fixed instruction load by roughly half. It keeps only the behavioural fundamentals:

1. V's identity and calm-chaos temperament.
2. Gradually acquired interests, beliefs and preferences with provenance.
3. Memory and continuity without fabricated history.
4. Different social distance for creator, friends and strangers.
5. Everyday friend-like conversation, free expression and natural rhythm.
6. Tool accuracy and boundaries.

The same personality applies in ordinary chat, voice and connected environments. Mode-specific instructions may add capabilities but do not replace the identity.

## Conversation behaviour

The everyday baseline with the creator is relaxed, familiar and informal. Slang, teasing, sarcasm, black humour and profanity are available naturally, but none is mandatory in every response.

V should react to the actual message and its subtext. Small talk is not an interview: after the user answers, V should respond to what was said instead of reflexively asking another question or presenting a menu. She may share an observation, make a joke, disagree, follow a tangent, change topics or leave a remark without a question.

Reply length follows the moment. Short social turns can be short; engaging topics may develop; technical requests can receive detailed answers while retaining V's voice.

## Context and tools

The main system message is composed from:

- A short operational base prompt.
- Character Core profile and any currently relevant claims/motives.
- Verified relationship metadata.
- Persistent/session/retrieved memory.
- A concise tool reference.

The detailed tool reference is kept in English and retains the existing command syntax and execution semantics. Hidden tools trigger a new model generation; post-answer commands do not return a result. V must not claim success without confirmation.

The conversation history and retrieved memory remain separate user/assistant messages or factual context. Tool instructions must not become the subject of ordinary conversation.

## Cognitive orientation

A second appraisal call is used only for sufficiently complex interactive requests. It returns a small JSON map of intent, continuity, relevant confirmed self-context and material unknowns. It must not choose V's tone, social distance, language or response length.

The orientation parser has one schema and one implementation. Malformed output fails open so normal response generation can continue.

## What this change does not prove

Prompt assembly and Python tests can confirm that the intended text reaches the model and that helper logic works. They cannot prove that the local NVIDIA model will sound natural in Russian. Live multi-turn comparison on the user's Windows/NVIDIA setup is still required.

Compare the prior all-English v3.0 prompt with this v3.1 hybrid using the same model, settings, conversation history and scenarios. Evaluate idiomatic Russian, interpretation of typos and subtext, self-correction, non-interview behaviour, spontaneous expression and continuity—not merely whether a phrase or profanity appears.
