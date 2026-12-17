# Sources

Each algorithm page cites a source by its key in this table. "Checked" means that the quote was found in the saved copy of the source. "Not read" means that no open copy was found: a page that depends on such a source says so.

| Key | Source | Defines | Status |
| :--- | :--- | :--- | :--- |
| `fiscus1997` | Fiscus, J. G. 1997. A post-processing system to yield reduced word error rates: Recognizer Output Voting Error Reduction (ROVER). IEEE ASRU 1997. | Progressive alignment into a word transition network (section 2.1); the score `Score(w) = α·N(w,i)/Ns + (1−α)·C(w,i)` with frequency, average confidence and maximum confidence (section 2.2) | Checked (SCTK HTML copy, formula read from its image) |
| `sctk_rover` | NIST SCTK, `rover` manual page. Formulas: `print_linear` in `src/sclite/rover.c`. | Options `-m` (methods `oracle`, `meth1`, `maxconf`, `avgconf`, `maxconfa`, `putat`), `-a` alpha (default 1.0), `-c` null confidence (default 0.0), `-T` word times in the word-to-word distance | Checked |
| `sctk_time_distance` | NIST SCTK, commit 9688a26 (usnistgov/SCTK): `src/sclite/word.c` `wwd_time_WORD` (lines 111-128), `doc/sclite.htm` "Time-Mediated Alignment" (lines 219-255), `src/sclite/rover.c` (lines 29-30, 281-282, 558-559). | Time-mediated word-to-word distance of `rover -T` and `sclite -T`: begin and end time differences, 0.001 for a different word, the duration for an insertion or a deletion | Checked (excerpt of the commit) |
| `sctk_net_dp` | NIST SCTK, commit 9688a26 (usnistgov/SCTK): `src/sclite/net_dp.c` (lines 57-175, 185-270, 528-572, 622-645). | Network alignment of `rover`: a cell is one arc of each network; the minimum is over the arcs that enter the from node of an arc, and the word-to-word distance of the cell is added after it | Checked (excerpt of the commit) |
| `sctk_ctm` | NIST SCTK, commit 9688a26 (usnistgov/SCTK): `doc/infmts.htm`, CTM format. | CTM record `F C BT DUR WORD [CONF]`, sort order, comment lines, alternation tags of reference files | Checked (excerpt of the commit) |
| `mangu2000` | Mangu, L., Brill, E., Stolcke, A. 2000. Finding consensus in speech recognition: word error minimization and other applications of confusion networks. Computer Speech and Language 14(4). arXiv cs/0010012. | Confusion networks; consensus hypothesis = highest posterior at each position (p. 6) | Checked (p. 6) |
| `stolcke2000` | Stolcke, A. et al. 2000. The SRI March 2000 Hub-5 conversational speech transcription system. | N-best ROVER (PDF p. 4, section 5.2) | Checked (prose); equations 1 and 2 only as an image |
| `schwenk2000` | Schwenk, H., Gauvain, J.-L. 2000. Improved ROVER using language model information. ISCA ITRW ASR2000. | Language model to break ties (PDF p. 3) | Checked |
| `hillard2007` | Hillard, D., Hoffmeister, B., Ostendorf, M., Schlüter, R., Ney, H. 2007. iROVER: improving system combination with classification. NAACL-HLT 2007 short papers, pp. 65–68. | A classifier selects the system for each output word (p. 65) | Checked |
| `hoffmeister2006` | Hoffmeister, B., Klein, T., Schlüter, R., Ney, H. 2006. Frame based system combination and a comparison with weighted ROVER and CNC. Interspeech 2006, pp. 537–540. | System weights on the confidence scores (p. 537, Eq. 2); frame-based combination (p. 538) | Checked (prose only) |
| `xu2011` | Xu, H., Povey, D., Mangu, L., Zhu, J. 2011. Minimum Bayes risk decoding and system combination based on a recursion for edit distance. Computer Speech and Language 25(4). | MBR decoding (Eq. 3 and 4 on p. 3, Figure 1 on p. 4) | Checked (preprint) |
| `stolcke2019` | Stolcke, A., Yoshioka, T. 2019. DOVER: a method for combining diarization outputs. IEEE ASRU 2019. arXiv:1909.08090. | Label mapping and weighted voting for each region (PDF p. 2) | Checked |
| `raj2021` | Raj, D. et al. 2021. DOVER-Lap: a method for combining overlap-aware diarization outputs. IEEE SLT 2021. arXiv:2011.01997. | Voting that can assign several speakers to one region (PDF p. 2) | Checked |
| `pavlichenko2021` | Pavlichenko, N., Stelmakh, I., Ustalov, D. 2021. CrowdSpeech and VoxDIY. NeurIPS Datasets and Benchmarks. arXiv:2107.01091. | ROVER as a crowd aggregation baseline (PDF p. 8); Crowd-Kit, Apache-2.0 | Checked |
| `rosti2007` | Rosti, A.-V. I. et al. 2007. Combining outputs from multiple machine translation systems. NAACL-HLT 2007, pp. 228–235. | TER alignment, MBR choice of the backbone (p. 229) | Checked |
| `matusov2006` | Matusov, E., Ueffing, N., Ney, H. 2006. Computing consensus translation from multiple machine translation systems using enhanced hypotheses alignment. EACL 2006, pp. 33–40. | Sum of arc probabilities with the same word and states (p. 35) | Checked |
| `li2019` | Li, J., Fukumoto, F. 2019. A dataset of crowdsourced word sequences: collections and answer aggregation for ground truth creation. AnnoNLP 2019, pp. 24–28. | Sequence Majority Voting (section 3.1), Sequence Maximum Similarity (3.2), RASA (3.3), p. 26 | Checked |
| `vanhalteren2001` | van Halteren, H., Zavrel, J., Daelemans, W. 2001. Improving accuracy in word class tagging through the combination of machine learning systems. Computational Linguistics 27(2), pp. 199–229. | Tagger votes weighted by overall precision (p. 202) | Checked |
| `brill1998` | Brill, E., Wu, J. 1998. Classifier combination for improved lexical disambiguation. COLING-ACL 1998, pp. 191–195. | Majority vote of taggers (p. 194) | Checked (fragment) |
| `stuner2017` | Stuner, B., Chatelain, C., Paquet, T. 2017. LV-ROVER: lexicon verified recognizer output voting error reduction. arXiv:1707.07432. | Frequency vote with lexicon verification (PDF p. 4) | Checked |
| `wang2022` | Wang, X. et al. 2022. Self-consistency improves chain of thought reasoning in language models. ICLR 2023. arXiv:2203.11171. | Majority vote over the final answers of sampled paths (p. 3) | Checked (fragment) |
| `chen2023hyporadise` | Chen, C. et al. 2023. HyPoradise: an open baseline for generative speech recognition with large language models. NeurIPS Datasets and Benchmarks. arXiv:2309.15701. | Generative correction of an N-best list (PDF p. 1) | Checked |
| `gusfield_steiner` | Gusfield, D. Steiner consensus strings. UC Davis ECS 222 course notes. | Bound on the centre string against the Steiner string | Checked |
| `shamir_lec05` | Shamir, R. Algorithms for molecular biology, lecture 5. Tel Aviv University. | Centre-star alignment, approximation ratio 2; progressive alignment after Feng and Doolittle 1987 | Checked (secondary source) |
| `evermann2000` | Evermann, G., Woodland, P. 2000. Posterior probability decoding, confidence estimation and system combination. | Confusion network combination | Not read |
| `sankar2005` | Sankar, A. 2005. Bayesian model combination (BAYCOM) for improved recognition. ICASSP 2005, pp. 845–848. | Bayesian combination | Not read |
| `goel2000` | Goel, V., Byrne, W. 2000. Minimum Bayes-risk automatic speech recognition. Computer Speech and Language 14(2). | Hypothesis-level MBR | Not read |
| `dawid1979` | Dawid, A. P., Skene, A. M. 1979. Maximum likelihood estimation of observer error-rates using the EM algorithm. Applied Statistics 28(1). | Annotator reliability by EM | Not read |
| `sim2007` | Sim, K. C. et al. 2007. Consensus network decoding for statistical machine translation system combination. ICASSP 2007. | MBR backbone under TER | Not read |
| `lee2002` | Lee, C., Grasso, C., Sharlow, M. 2002. Multiple sequence alignment using partial order graphs. Bioinformatics 18(3). | Partial order alignment | Not read |
| `kheang2015` | Kheang, S., Katsurada, K., Iribe, Y. 2015. Model prioritization voting schemes for phoneme transition network-based grapheme-to-phoneme conversion. CIST 2015. | ROVER for G2P with model priority | Not read |
| `bisani2004` | Bisani, M., Ney, H. 2004. Bootstrap estimates for confidence intervals in ASR performance evaluation. ICASSP 2004. | Eq. 1 to 7 and footnote 2 (PDF p. 1 to 2); eq. 8 and 9 (p. 3) | Checked |
| `original` | Original to pyrover. | — | — |

The saved copies are in the maintainer's papers library. The library is not part of this repository.
