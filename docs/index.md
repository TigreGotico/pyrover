# pyrover documentation

1. [Architecture contract](contract.md): the data model, the stage protocols and the fixed rules.
2. [Output times](times.md): the rules and flags for token times.
3. [Sources](sources.md): the sources that the algorithm pages cite.
4. [Performance](performance.md): speed and memory, and how to measure them.
5. [Source order](order.md): the merge orders and how they make the output independent of the caller order.
6. [Alignment costs](costs.md): `ZeroOne`, `CharCost`, `DistanceCost`, `TimeCost` and when each helps.
7. [Readers and joins](io.md): segment files, Vosk JSON, word lists, CTM and RTTM files, hOCR and ALTO text, `union_segments`, `join_segments` and `cut`.
8. [Policies](policies.md): `Abstain` replaces a contested slot, `Protect` guards classes of words, `Arbitrate` asks a judge about a contested span and `Blend` applies a scorer.
9. [Member gaps](gaps.md): a source that is silent over a long run does not vote there.
10. [Metrics](metrics.md): `edit_counts`, `wer`, `alignment`, `class_counts`, `oracle_wer` and `sum_of_pairs`.
    - [Translation edit rate](ter.md): `ter`, the edit rate with shifts of blocks of words.
11. [Confidence intervals](evaluation.md): bootstrap intervals for the WER and the paired bootstrap for two systems.
12. [Chunks](chunks.md): `Result.chunks` cuts a result into independent results at slots where the sources agree.
13. [Benchmark](benchmark.md): the classes against the best single recogniser on six public speech sets.
14. [Shared errors](shared-errors.md): when a vote loses to the best single source on simulated sources that make the same errors.
15. [Tune](tune.md): `tune.select` chooses the sources, their number and the parameters by cross-validation over groups.
16. [Calibration](calibration.md): `Calibrate` maps the confidences of each source to probabilities; `nce` and `ece` measure them.
17. [Diagnostics](diagnostics.md): `agreement`, `error_overlap` and `contested` tell why a combination helps or not.
18. [Command line](cli.md): `pyrover combine`, `score`, `inspect`, `diagnose` and `tune` work on files, with no Python code.
19. [Robustness](robustness.md): the fuzz of the network invariants, its inputs, its invariants and its result.
20. [Aligners](aligners.md): `given`, `centroid`, centre-star, iterative and positional alignment, compared on sum-of-pairs, order sensitivity and word error rate.
    - [Alignment compared](algorithms/alignment-compared.md): progressive, iterative, star and POA alignment on simulated sources, with paired intervals.
21. [Cross-scoring](cross-scoring.md): `cross_posteriors` changes a matrix of model scores into source weights, and the effect in a simulation.
22. Algorithms:
   - [ROVER](algorithms/ROVER.md): frequency vote.
   - [AvgConfidenceROVER](algorithms/AvgConfidenceROVER.md): vote share and average confidence.
   - [MaxConfidenceROVER](algorithms/MaxConfidenceROVER.md): vote share and maximum confidence.
   - [SCTKROVER](algorithms/SCTKROVER.md): the SCTK `rover` methods.
   - [OracleROVER](algorithms/OracleROVER.md): the path with the fewest errors against a reference, as a result.
   - [TimeROVER](algorithms/TimeROVER.md): alignment by word times, as in `rover -T`.
   - [WeightedROVER](algorithms/WeightedROVER.md): frequency vote with source weights.
   - [StarROVER](algorithms/StarROVER.md): the centre-star alignment: every source is aligned to the most central source.
   - [IterativeROVER](algorithms/IterativeROVER.md): a base alignment, refined by the realignment of each source with the others.
   - [POAROVER](algorithms/POAROVER.md): partial order alignment and the heaviest-link consensus path.
   - [MinRiskROVER](algorithms/MinRiskROVER.md): lowest expected edit distance.
   - [CrowdKitROVER](algorithms/CrowdKitROVER.md): the ROVER of Crowd-Kit, with weights and minimum risk.
   - [SplitMergeROVER](algorithms/SplitMergeROVER.md): the Crowd-Kit vote with a repair of split and merged words.
   - [LVROVER](algorithms/LVROVER.md): token-count vote, positional alignment and a vote with a lexicon check.
   - [ConfusionNetworkCombination](algorithms/ConfusionNetworkCombination.md): alignment of confusion networks and a vote on the summed posteriors.
   - [NBestROVER](algorithms/NBestROVER.md): all hypotheses of N-best lists vote, with posterior weights.
   - [LMROVER](algorithms/LMROVER.md): an n-gram model chooses among the tied words, and the ARPA format.
   - [BayesROVER](algorithms/BayesROVER.md): the vote weighs each source by its accuracy, counted on a development set, and the `ReliabilityVoter`.
   - [AgreementROVER](algorithms/AgreementROVER.md): accuracies counted against the consensus of the sources, without references, and the `ReliabilityVoter`.
   - [ClassAwareROVER](algorithms/ClassAwareROVER.md): one accuracy for each source and class of word, counted on a development set, and the `ClassReliabilityVoter`.
   - [NaiveBayesROVER](algorithms/NaiveBayesROVER.md): the vote of Boschetti et al. for OCR: the key with the highest product of the probabilities P(key of each source | key), counted on items with a reference, and the prior.
   - [DawidSkeneROVER](algorithms/DawidSkeneROVER.md): the same vote with accuracies that EM learns without references, and its limit with sources that share errors.
   - [IROVER](algorithms/IROVER.md): a classifier, trained against references, chooses the candidate of each slot, and `LogisticRegression`.
   - [LabelROVER](algorithms/LabelROVER.md): weighted voting of label sequences that are already aligned, with the precision and recall of each source and tag, counted on a development set.
   - [TagPairROVER](algorithms/TagPairROVER.md): stacked voting of label sequences: every pair of sources votes with the probability of each tag given the two tags, counted on a training set. The winner can be a tag that no source proposed.
   - [WPDVROVER](algorithms/WPDVROVER.md): stacked voting with the probability of each tag given every subset of the source tags, weighted by the size of the subset.
   - [CharROVER](algorithms/CharROVER.md): ROVER on characters, for OCR text, and the region vote of the ISRI `vote` program. The output word can be a word that no source wrote.
   - [TwoLevelROVER](algorithms/TwoLevelROVER.md): a word vote, then a character vote in each slot that the word vote leaves open, as for the numbers of an OCR ensemble.
   - [ConsensusMT](algorithms/ConsensusMT.md): translations reordered to a TER skeleton, then aligned and voted, with the choice of every source as skeleton and N-best input.
   - [IntervalVote](algorithms/IntervalVote.md): vote on labelled intervals of a continuous axis, with labels in one space.
   - [DOVER](algorithms/DOVER.md): the same vote after a mapping of anonymous labels, as in speaker diarization, and `interval_error`.
   - [DOVERLap](algorithms/DOVERLap.md): the mapping of all sources at once and a vote that keeps several labels in one region, for sources with overlap.
   - [AcousticROVER](algorithms/AcousticROVER.md): vote share and an outside score of each candidate, such as the forced-alignment likelihood of a window of audio.
   - [DistanceCost](algorithms/DistanceCost.md): the alignment cost with a distance from the caller.
23. Selection of a whole hypothesis: the output is one source, not a new word string.
   - [MBRSelect](algorithms/MBRSelect.md): lowest expected edit distance to all sources.
   - [ConfidenceSelect](algorithms/ConfidenceSelect.md): highest mean token confidence times weight.
   - [MajoritySelect](algorithms/MajoritySelect.md): the answer with the most summed weight.
   - [EmbeddingSelect](algorithms/EmbeddingSelect.md): the answer closest to the mean or to the other answers in an embedding space.
   - [OracleSelect](algorithms/OracleSelect.md): the source with the fewest errors against a reference.
   - [HybridSelect](algorithms/HybridSelect.md): the vote of a `ROVER` when the sources agree, else a choice.
24. Domains: recipes for one kind of token.
   - [Grapheme-to-phoneme](domains/g2p.md): phone strings of several g2p systems, aligned with a phone distance.
   - [OCR](domains/ocr.md): characters as tokens, `CharROVER`, `TwoLevelROVER`, rank weights and `NaiveBayesROVER`, with a simulation of four engines.
   - [Language model samples](domains/llm.md): the vote over sampled outputs of a language model, with weights from token log probabilities.
   - [Crowd answers](domains/crowd.md): `read_crowd` and the classes on CrowdSpeech, against the published baselines.
