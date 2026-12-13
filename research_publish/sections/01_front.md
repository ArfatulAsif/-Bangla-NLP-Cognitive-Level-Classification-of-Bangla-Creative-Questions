# Does the Stimulus Matter? A Multi-Subject Benchmark and Stimulus-Aware Transformers for Bloom-Level Classification of Bangla Creative (Srijonshil) Questions

**Ilteza Rahman, Maeesha Ishrat, Arafatul Islam Asif**
Department of Computer Science & Engineering, Metropolitan University, Sylhet, Bangladesh

---

## Abstract

Bangladesh's secondary and higher-secondary examinations use creative (Srijonshil) questions: a stimulus
(উদ্দীপক) followed by four sub-questions ক–ঘ meant to test knowledge, comprehension, application and
higher-order ability (Bloom levels C1–C4). We present **SrijonBloom**, a dataset of 5,129 creative questions
(20,502 sub-questions) from seven subjects with level labels and a reproducible cleaning pipeline. On it we
benchmark eleven models under one leakage-safe protocol with cluster-bootstrap intervals: rules, TF-IDF
classifiers, recurrent networks, four fine-tuned transformers, a BERT–BiLSTM hybrid and a proposed
Stimulus-Aware Gated Transformer (SAGT). From the question alone BanglaBERT reaches 0.939 macro-F1. With slot
and stimulus all models reach 0.967–0.973, about one point above the slot template alone (0.962), and the best
recovers 57 % of the 3.8 % of items that depart from the template. We then ask whether the level depends on
the stimulus, using seven complementary analyses: held-out mutual information, V-usable information with
Shapley decomposition, transformer ablations with a placebo stimulus, a natural experiment on 1,502 matched
questions, cluster-robust regression on stimulus properties, counterfactual stimulus edits and attribution.
Once the question and its slot are known, the stimulus adds 0.38 % of the label entropy and improves no
model significantly; the same question under a different stimulus of the same subject keeps its human label
in 97.8 % of cases. The stimulus matters only for the C2-versus-C3 decision in slot গ, mainly in two subjects,
where the departures from the template follow subject-specific labelling conventions. SAGT's learned gate
admits the stimulus only for ঘ items, and its predictions are unchanged by any stimulus edit. The cognitive
level of a creative question is set by the question, not by its scenario.

**Keywords:** Bloom's taxonomy · cognitive-level classification · Bangla NLP · educational NLP · Srijonshil
questions · BanglaBERT · V-usable information · counterfactual analysis
