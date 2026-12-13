## 3. The SrijonBloom Dataset

### 3.1 Collection and annotation

Creative questions were collected from NCTB textbooks, guidebooks, school and college test papers and SSC/HSC
board examination papers for classes 6, 7, 8, 9, SSC and HSC. Printed material was digitised with OCR-assisted
extraction and verified manually. Each record stores metadata (class, subject, chapter or story, topic,
source, year), the stimulus, the four sub-questions ক–ঘ and one cognitive-level label per sub-question
(C1–C4), assigned by the research team following the revised Bloom's taxonomy and the NCTB guidelines and then
reviewed for consistency. The workbook has one tab per subject; Business Studies groups Entrepreneurship,
Business Organisation & Management and Finance & Banking, and Home Science is combined with Work & Life
Education. Islamic Studies was added to the subjects listed in the proposal.

### 3.2 Cleaning and normalisation

A reproducible pipeline (released with the data) converts the workbook into analysis-ready files:

1. **Structural repair.** Bilingual two-row headers are detected and mapped to canonical columns; 470 empty
   duplicated columns are dropped; one row with shifted cells is re-aligned.
2. **Cleaning.** Slot markers (`ক.`, `(খ)`), score marks and markup are stripped from questions, since a
   leftover marker would leak the label.
3. **Unicode normalisation.** NFC, unification of precomposed and decomposed nukta letters (য়, ড়, ঢ় are
   Unicode composition exclusions), removal of zero-width characters, and unification of quotes, dashes and
   digits — 20,569 edits in total. Before normalisation **50.8 % of questions and 77.7 % of stimuli contained
   BanglaBERT `[UNK]` tokens; afterwards 0.0 %.**
4. **Label verification.** Label cells mixed codes and names (“C3”, “C3 – প্রয়োগ”, “C4 (Analyze)”). The
   code is treated as authoritative; 292 cells carried a consistent name, 115 a name that contradicted the
   code (logged), and 5 were missing.
5. **De-duplication.** 16 exact duplicate creative questions were removed; 6 sub-questions without text or a
   valid label were dropped. Stimuli reused with small edits were grouped by character-n-gram TF-IDF
   similarity (cosine ≥ 0.85): 164 groups covering 345 creative questions.
6. **Label consistency.** 1,513 question texts occur more than once; 25 of them (63 items) carry conflicting
   labels, which caps the accuracy of any text-only classifier at 99.88 %.

### 3.3 Statistics

The final dataset contains **5,129 creative questions and 20,502 labelled sub-questions** (Table 1). Labels are
nearly balanced: C1 25.8 %, C2 27.5 %, C3 21.8 %, C4 24.9 %. The median sub-question has 9 words and the
median stimulus 49 words.

**Table 1.** SrijonBloom by subject. *Non-canonical* = sub-questions whose level differs from the template
level of their slot.

| subject | creative questions | sub-questions | classes | non-canonical |
|---|---:|---:|---|---:|
| Bangladesh & Global Studies (BGS) | 1,022 | 4,087 | 6–9, SSC | 13.3 % |
| Bangla 1st Paper (BAN) | 2,163 | 8,643 | 6–9, SSC, HSC | 0.2 % |
| Business Studies (BUS) | 1,331 | 5,323 | SSC, HSC | 4.8 % |
| Civics & Good Governance (CIV) | 366 | 1,462 | HSC | 0.8 % |
| Home Science & Work-Life (HOM) | 69 | 276 | 7 | 0.0 % |
| Agriculture Studies (AGR) | 46 | 184 | 7 | 0.0 % |
| Islamic Studies (ISL) | 132 | 527 | HSC | 0.0 % |
| **Total** | **5,129** | **20,502** | 6 – HSC | **4.0 %** |

### 3.4 The slot template and non-canonical items

Figure 1 shows the joint distribution of slot and level. ক is always C1, ঘ is C4 in 99.8 % of cases, and the
only real variation is in খ (152 items labelled C1 instead of C2) and গ (656 items labelled C2 instead of C3).
Predicting the template level of each slot is correct for **95.98 %** of all sub-questions (96.21 % of the test
split). This *structural prior* is the baseline every model must beat, and the **4.0 % non-canonical items**
are the only ones on which the text has to override the template. They are concentrated in two subjects: in
Bangladesh & Global Studies 42.3 % of গ items and 10.8 % of খ items are non-canonical, and in Business Studies
16.2 % of গ items; in Bangla, Home Science, Agriculture and Islamic Studies there are almost none.

![Figure 1](figures/slot_label_structure.png)

**Figure 1.** Level distribution within each slot (all subjects).

![Figure 2](figures/label_distribution_by_subject.png)

**Figure 2.** Level distribution by subject.

### 3.5 Splits

Splits are made at the level of creative questions, with all members of a near-duplicate stimulus group kept on
the same side, using stratified group k-fold (20 folds; 14 train / 3 validation / 3 test) stratified by
subject × presence of a non-canonical item (seed 42). This yields 14,320 / 3,094 / 3,088 sub-questions
(3,583 / 774 / 772 creative questions) with matching label and non-canonical distributions (test: 3.8 %
non-canonical). Unit tests verify that no stimulus group or creative question crosses a split boundary.
