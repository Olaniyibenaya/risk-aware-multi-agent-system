# Risk-Aware, Self-Correcting Multi-Agent System for Mental Well-Being Check-Ins

**A research prototype exploring how multiple AI agents can work together to recognise emotional context, assess potential risks, and revise response decisions during mental well-being conversations.**

`Python` · `LangGraph` · `Ollama` · `Qwen3` · `Gradio` · `Multi-Agent AI` · `Conversational AI`

## Overview

When someone talks about their emotional difficulties, the meaning of what they say often depends on the wider conversation. A response that seems appropriate for one message may no longer be suitable when new information becomes available.

This project explores whether a multi-agent architecture can support more context-aware and risk-sensitive conversations.

Rather than relying on a single language model to interpret the user's message and immediately generate a response, the system separates several responsibilities across specialised components.

The prototype incorporates emotional context recognition, contextual risk assessment, response decision-making, self-correction, and conversation memory.

It is a research system, not a clinical diagnostic tool or a substitute for professional mental health care.

## Research Motivation

A central question behind this work is:

**Can a multi-agent system make more context-sensitive response decisions by evaluating emotional information, tracking conversational context, and revising decisions when necessary?**

The project investigates this question through the design, implementation, and evaluation of a risk-aware conversational AI architecture.

## System Features

### 1. Emotion Recognition

Analyses user messages to identify emotional information relevant to the conversation.

### 2. Contextual Risk Assessment

Evaluates potential safety concerns using information from the current message and available conversational context.

### 3. Multi-Agent Decision-Making

Uses specialised components to support the interpretation and selection of appropriate response strategies.

### 4. Decision Self-Correction

Provides a mechanism for reviewing and revising response decisions before producing the final answer.

### 5. Conversation Memory

Maintains relevant information across conversation turns, allowing the system to consider changes in the user's situation.

### 6. Interactive Gradio Interface

Includes a conversational interface with an animated 2D avatar capable of displaying different facial expressions.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| LangGraph | Multi-agent workflow orchestration |
| Ollama | Local language model execution |
| Qwen3 | Language model |
| Gradio | Interactive user interface |
| Conversation memory | Multi-turn contextual awareness |

## Evaluation

The research compares a baseline Qwen implementation against the multi-agent system.

The latest evaluation design includes:

- 120 questions drawn from CounselChat.
- 20 two-turn conversations, representing 40 conversational turns.
- Comparison between baseline Qwen and Multi-Agent System v2.3.
- Assessment of response latency, reliability, risk classifications, decision corrections, and failures.

These experiments are intended to examine the behaviour and limitations of the proposed architecture.

**Detailed quantitative findings will be added after the results are finalised and approved for public release.**

## Research Scope and Limitations

This project focuses on architectural design and experimental evaluation rather than clinical deployment.

Emotion interpretation and risk assessment performed by language models may be inaccurate. Self-correction does not guarantee that every response is safe or appropriate.

The system should not be used as an independent crisis-response service or relied upon for medical decisions.

The evaluation also does not establish clinical effectiveness or generalisability to real-world mental health settings.

## Future Research Direction

This project contributes to my wider research interest in human–robot interaction and socially assistive robotics.

A future research direction is:

**Learning Context-Dependent Emotional-Support Strategies in Socially Assistive Robots.**

The broader objective is to investigate how socially assistive systems can adapt their supportive behaviour to conversational context, changing emotional information, and individual needs.

The current project provides an opportunity to study these questions within a conversational AI architecture before investigating their application to robotic systems.

## Project Status

**Research prototype — implemented and evaluated; dissertation documentation in progress.**

Source code, demonstrations, detailed architecture diagrams, and evaluation findings may be made available as publication and research requirements permit.

## Author

**Folaranmi Olaniyi Erastus**

Mechatronics Engineering | MSc Information Technology (Artificial Intelligence)

Research interests: Multi-Agent Systems, Conversational AI, Human–Robot Interaction, and Socially Assistive Robotics.

[GitHub](https://github.com/Olaniyibenaya)

---

*Research prototype for academic investigation. Not intended for clinical or emergency use.*
