# V Prompt Architecture

**Version:** 3.0  
**Branch:** `feature/character-core`

## Language separation

The stable instruction layer is written in English to test whether the selected model follows behavioural requirements more consistently. The conversation itself remains Russian:

- System identity, social and communication rules: English.
- Tool operations: concise English reference.
- User messages, assistant history, memories and retrieved facts: original language; Russian is not translated.
- User-facing responses: fluent, natural Russian unless another language is explicitly requested.
- Short Russian register examples illustrate conversational tone; they are not lines to copy.

English instructions do not guarantee better Russian dialogue. They are an A/B-testable hypothesis, not a claim that the model has become a better conversationalist.

## Compact identity core

The rendered identity sections have been reduced from approximately 11,500 characters to approximately 4,830 characters plus a short header. The earlier 23,200-character figure was the size of the Python source file, not the text sent to the model. The main operational base prompt fell from approximately 1,960 to 670 characters, and the tool reference from approximately 4,890 to 2,010 characters. Excluding variable memories and conversation history, this cuts the fixed instruction load by roughly half. It keeps only the behavioural fundamentals:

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

The new English identity core should be compared against the previous Russian prompt using the same model, settings and dialogue scenarios. Evaluate naturalness, reading of subtext, non-interview behaviour, spontaneous expression and continuity—not merely whether a phrase or profanity appears.
