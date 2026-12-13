## 7. Conclusion

We built SrijonBloom, a cleaned and documented dataset of 5,129 Bangla creative questions and 20,502
sub-questions from seven subjects, labelled with Bloom levels C1–C4. On it we benchmarked eleven models from
every family in the Bloom-classification literature under one leakage-safe protocol, and asked whether the
level of a sub-question depends on its উদ্দীপক.

**Models (RQ2).** From the question alone, BanglaBERT is the strongest classifier (0.939 macro-F1), ahead of
recurrent, classical and rule-based models and bangla-bert-base, and statistically tied with MuRIL, XLM-R
and the BanglaBERT–BiLSTM hybrid. With
slot and stimulus every model reaches 0.967–0.973, about one point above the slot template alone (0.962). The
remaining difficulty is concentrated in the 3.8 % of items that break the template, of which the best model
recovers 57 %, and in Bangladesh & Global Studies. Models transfer to an unseen subject with a loss of about
eight macro-F1 points from the question alone.

**The stimulus (RQ3–RQ5).** The cognitive level is determined by the question, its slot and its cognitive cue.
Once these are known, the stimulus adds 0.38 % of the label entropy, it does not improve any model
significantly, and a random stimulus from the same subject serves equally well overall. Human labels of the
same question under different stimuli of the same subject agree in 97.8 % of cases. The stimulus matters at
the margin: in slot গ, for the C2-versus-C3 decision, in two subjects, where a model does read the scenario
and a mismatched scenario misleads it. Even there, the departures from the template follow subject-specific
labelling conventions more than scenario content, and changes to the stimulus move a model's prediction
mostly back to the template level. A model given its own channel and gate for the stimulus learned to shut it
for every slot except ঘ and to ignore stimulus edits entirely.

**Answer to the motivating question.** Does the cognitive level depend on the উদ্দীপক? Almost not: by less than
half a percent of the label uncertainty once the question is known. It depends on the question type and its
position in the creative question, and the residual variation reflects how each subject labels its গ
questions. Changing the stimulus changes the level only rarely, only in গ, and mostly towards the template.

**Future work.** (1) A second, independent annotation of the template-breaking and গ items, to measure
agreement and to harmonise the subject conventions we found. (2) Seed-replicated training and larger
template-breaking samples, to narrow the intervals around the hardest items. (3) Controlled item writing, in
which teachers write several scenarios for one question and label each, to test stimulus effects with
human relabelling rather than model edits. (4) Extending the benchmark to C5–C6 and to other
scenario-based formats, where the scenario may carry more of the cognitive demand.

### Data and code availability

The cleaning pipeline, splits, all eleven models, the stimulus-effect analyses and the scripts that regenerate
every table and figure in this paper are released with the dataset (repository root `README.md`;
`scripts/run_all.sh` or `scripts/run_all.ps1`).
