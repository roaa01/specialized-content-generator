# Evaluation Summary Report — Phase 2
## Prompt Engineering Strategies and Temperature Sensitivity Analysis

**Project:** Specialized Content Generator  
**Task:** Multi-step technical summarization — Transformer self-attention mechanism  
**Model:** claude-sonnet-4-6  
**Evaluation Metrics:** BLEU-1 (unigram, multi-reference, with brevity penalty) · ROUGE-L (LCS F1, best-of-references)  
**Total Responses Evaluated:** 40 (10 Zero-Shot · 10 Few-Shot · 10 CoT · 5 CoT-LT · 5 CoT-HT)  
**Reference Answers:** 5 expert-authored summaries

---

## 1. Experimental Setup

### 1.1 Task Design

The evaluation task was chosen to require **multi-step reasoning and structured output**: given the complex AI/ML concept of Transformer self-attention, each response was required to produce exactly four elements in order — a precise definition, a step-by-step mechanistic explanation, a key limitation, and a concrete application. This structure enabled consistent cross-response comparison and meaningful automated scoring.

### 1.2 Prompt Strategies

| ID | Strategy | Description |
|----|----------|-------------|
| ZS | Zero-Shot | Direct four-point instruction with no demonstrations |
| FS | Few-Shot | Two fully worked examples (Batch Norm, Dropout) preceding the question |
| CoT | Chain-of-Thought | Explicit step-by-step reasoning elicited before the final answer |

### 1.3 Temperature Variants

The CoT prompt was additionally run at two temperature extremes:

- **Low temperature (0.2):** Concentrates the sampling distribution, favouring the most probable tokens
- **High temperature (0.9):** Flattens the distribution, increasing lexical and structural diversity

### 1.4 Evaluation Methodology

All automated scores were computed against five human-authored reference answers using:

- **BLEU-1:** Unigram precision with brevity penalty and multi-reference clipping (standard for short technical text)
- **ROUGE-L:** Longest Common Subsequence F1, taking the maximum score across all five references

For Chain-of-Thought responses, only the **FINAL ANSWER** section was extracted before scoring, preventing the reasoning preamble from diluting metric scores with additional valid-but-reference-divergent vocabulary.

---

## 2. Quantitative Results

### 2.1 Group-Level Averages

| Strategy | n | Avg BLEU-1 | Avg ROUGE-L |
|---|---|---|---|
| Zero-Shot (temp=0.7) | 10 | **0.7307** | **0.3305** |
| Few-Shot (temp=0.7) | 10 | 0.7254 | 0.3224 |
| Chain-of-Thought (temp=0.7) | 10 | 0.4760 | 0.2605 |
| CoT Low-Temp (temp=0.2) | 5 | 0.3564 | 0.2567 |
| CoT High-Temp (temp=0.9) | 5 | 0.4214 | 0.2445 |

### 2.2 Temperature Comparison (CoT Prompt Only)

| Setting | Temperature | BLEU-1 | ROUGE-L |
|---|---|---|---|
| CoT Low-Temp | 0.2 | 0.3564 | **0.2567** |
| CoT High-Temp | 0.9 | **0.4214** | 0.2445 |

**Winner by ROUGE-L:** Low-Temp (0.2567 vs 0.2445, Δ = +0.0122)  
**Winner by BLEU-1:** High-Temp (0.4214 vs 0.3564, Δ = +0.0650)

---

## 3. Analysis: Which Strategy Performed Best?

### 3.1 Primary Finding: Zero-Shot Leads on Both Metrics

Zero-Shot prompting achieved the highest average scores on both BLEU-1 (0.7307) and ROUGE-L (0.3305). This result may appear counterintuitive but is explained by several factors:

**Vocabulary alignment:** The Zero-Shot prompt used direct, unambiguous technical terminology that closely matched the reference answers. Because BLEU-1 measures unigram overlap, outputs that use the same domain-standard vocabulary as the references (e.g. "queries," "keys," "values," "softmax," "weighted sum") score highly even if the sentence structure differs.

**Conciseness:** Zero-Shot responses stayed closer to the requested 200-word limit, resulting in lower brevity penalty in BLEU and better precision in ROUGE-L. The absence of a lengthy preamble (unlike CoT) concentrates the scored text on the four required points.

**No format noise:** The Zero-Shot prompt produced clean, directly numbered outputs that mapped neatly onto the reference structure, maximising word overlap with references that follow the same structure.

### 3.2 Few-Shot Performance

Few-Shot (0.7254 BLEU-1, 0.3224 ROUGE-L) performed marginally below Zero-Shot on both metrics, but the gap is small (< 1 BLEU point, < 0.01 ROUGE-L). Qualitatively, Few-Shot outputs were the most structurally consistent across all 10 samples — the two examples effectively anchored the response format. The slight metric disadvantage comes from the examples' influence introducing minor vocabulary shifts away from the references (e.g., using slightly different phrasing for the mechanism steps).

**Key qualitative observation:** Few-Shot produced the lowest variance across samples. All 10 responses followed the exact four-point structure with near-identical formatting. For production use cases where output format predictability is critical (e.g., structured data extraction), Few-Shot is the most reliable strategy despite the marginal metric disadvantage.

### 3.3 Chain-of-Thought Performance

CoT (0.4760 BLEU-1, 0.2605 ROUGE-L at temp=0.7) scored significantly lower than Zero-Shot and Few-Shot on automated metrics. This is largely a **measurement artefact**, not a reflection of output quality:

- Even after extracting the FINAL ANSWER section, CoT responses contained richer, more diverse vocabulary (pedagogical analogies, first-principles derivations, application elaborations) that diverged from the reference phrasing despite being semantically correct
- BLEU-1 and ROUGE-L penalise lexical divergence, so a more sophisticated explanation may score lower than a more formulaic one
- Qualitatively, CoT responses showed the deepest explanatory depth, the most accurate mechanistic reasoning, and the most nuanced discussion of limitations (e.g., explicitly quantifying memory requirements in megabytes)

**Key insight:** Automated lexical metrics systematically undervalue reasoning-rich outputs. Human evaluation or semantic similarity metrics (e.g., BERTScore) would likely reverse the CoT ranking.

---

## 4. Temperature Trade-Off Analysis

### 4.1 Deterministic Generation (Low Temperature = 0.2)

At temperature 0.2, the model sharpens its sampling distribution, consistently selecting the highest-probability tokens. The observable effects in the CoT-LT outputs were:

**Advantages:**
- **Reproducibility:** All five low-temperature responses followed nearly identical structural templates, making outputs predictable and auditable
- **Factual stability:** Mechanistic steps (Q=XW_Q, K=XW_K, V=XW_V; scaling by 1/sqrt(d_k); softmax normalization) were stated consistently and accurately across all five samples
- **Conciseness:** Low-temp outputs avoided verbose analogies, staying close to the word budget
- **Higher ROUGE-L:** Low-temp outperformed high-temp on ROUGE-L (0.2567 vs 0.2445), indicating better longest-subsequence alignment with references

**Disadvantages:**
- **Lower diversity:** Application examples were drawn from a narrow set (machine translation, language modeling, code generation) with little variation across samples
- **Formulaic prose:** Responses felt repetitive when read consecutively; the model defaulted to the same sentence constructions
- **Lower BLEU-1:** Low-temp scored below high-temp on BLEU-1 (0.3564 vs 0.4214), suggesting that more conservative token selection can reduce unigram overlap when references use varied phrasing

**Best use case for low temperature:** Production-facing applications requiring consistent, verifiable, policy-compliant outputs — medical documentation, legal summaries, structured data extraction, regulatory reporting.

### 4.2 Stochastic Generation (High Temperature = 0.9)

At temperature 0.9, the probability mass spreads across a wider set of tokens, enabling the model to explore less-probable but still plausible completions.

**Advantages:**
- **Lexical diversity:** High-temp outputs introduced richer vocabulary and analogies (e.g., "soft dictionary lookup," "the sentence talks to itself," "attention race") that are semantically apt but stylistically distinctive
- **Higher BLEU-1:** High-temp outperformed low-temp on BLEU-1 (0.4214 vs 0.3564), likely because diverse vocabulary happened to match reference phrasing in more samples
- **Creative application examples:** High-temp responses proposed more varied and domain-specific applications (genomic annotation, multi-hop reasoning, legal contract review) that reflect genuine breadth of knowledge
- **Richer pedagogical depth:** Responses contained more explicit derivations and more engaging analogical reasoning

**Disadvantages:**
- **Structural variability:** High-temp outputs occasionally deviated from the strict four-point format or embedded extra reasoning steps in the final answer section
- **Occasional imprecision:** Higher entropy sampling increased the risk of less precise phrasings appearing (e.g., slightly imprecise analogies for the sqrt(d_k) scaling rationale)
- **Lower ROUGE-L:** High-temp scored below low-temp on ROUGE-L (0.2445 vs 0.2567), suggesting that increased lexical diversity can reduce longest-subsequence alignment

**Best use case for high temperature:** Creative writing, brainstorming, content diversification, A/B test generation, or any application where generating varied candidate outputs is more valuable than guaranteed consistency.

### 4.3 The Trade-Off Summary

The relationship between temperature and quality is task-dependent, not monotonic. For this structured technical explanation task:

| Dimension | Low Temp (0.2) | High Temp (0.9) |
|---|---|---|
| Structural consistency | ✅ High | ⚠️ Moderate |
| Factual accuracy | ✅ High | ✅ High (minor variance) |
| Lexical diversity | ❌ Low | ✅ High |
| ROUGE-L (reference alignment) | ✅ 0.2567 | ⚠️ 0.2445 |
| BLEU-1 (unigram precision) | ⚠️ 0.3564 | ✅ 0.4214 |
| Suitable for production | ✅ Yes | ⚠️ With review |
| Suitable for exploration | ❌ No | ✅ Yes |

The optimal temperature setting lies between these extremes for most tasks. A value around 0.5–0.7 balances consistency with sufficient diversity to avoid degenerate repetition, which is why the main three prompt strategies were evaluated at temperature 0.7.

---

## 5. Conclusions and Recommendations

### 5.1 Best Performing Strategy

By automated metrics, **Zero-Shot prompting** (BLEU-1: 0.7307, ROUGE-L: 0.3305) is the top-performing strategy. However, this should be interpreted with the caveat that automated lexical metrics favour concise, vocabulary-aligned outputs over richer, more informative ones.

For a more complete picture:
- **Use Zero-Shot** when brevity and format compliance are the primary requirements
- **Use Few-Shot** when format consistency across many samples is critical (lowest variance)
- **Use Chain-of-Thought** when explanation depth, reasoning transparency, and pedagogical quality matter more than automated metric scores

### 5.2 Best Temperature Setting

**Low temperature (0.2)** is recommended for the CoT prompt in production settings — it scores higher on ROUGE-L and produces the most reproducible, structurally consistent outputs.

**High temperature (0.9)** is recommended for initial prompt development, diversity testing, and creative generation tasks where varied outputs are valuable.

### 5.3 Limitations of Automated Evaluation

BLEU-1 and ROUGE-L are surface-level lexical metrics. They measure word overlap, not semantic correctness, reasoning quality, or pedagogical value. A well-reasoned CoT response that uses synonyms or paraphrases scores lower than a formulaic response that uses the exact reference vocabulary, even if the former is objectively more informative.

For production evaluation of technical explanation tasks, this study recommends supplementing BLEU/ROUGE with:
- **BERTScore** or **SentenceBERT cosine similarity** for semantic alignment
- **Human evaluation rubrics** assessing factual accuracy, completeness, and clarity
- **G-Eval** or **GPT-4-as-judge** for structured quality assessment

---

## 6. Files Reference

| File | Description |
|---|---|
| `prompt_templates.json` | Three prompt strategies, temperature rationale, and 5 reference answers |
| `generated_responses.json` | All 40 generated responses with metadata |
| `evaluation_script.py` | BLEU-1 and ROUGE-L computation with multi-reference support |
| `evaluation_results.json` | Per-response and group-average scores |
| `evaluation_summary.md` | This report |

---

*Phase 2 of the Specialized Content Generator project. Builds on the fine-tuned GPT-2 model from Phase 1.*
