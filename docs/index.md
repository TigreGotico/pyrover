# pyrover documentation

1. [Architecture contract](contract.md): the data model, the stage protocols and the fixed rules.
2. [Output times](times.md): the rules and flags for token times.
3. [Policies](policies.md): `Abstain` replaces a contested slot.
4. [Sources](sources.md): the sources that the algorithm pages cite.
5. [Performance](performance.md): speed and memory, and how to measure them.
6. [Readers and joins](io.md): segment files, Vosk JSON, `union_segments`, `join_segments` and `cut`.
7. [Source order](order.md): the merge orders and how they make the output independent of the caller order.
8. Algorithms:
   - [ROVER](algorithms/ROVER.md): frequency vote.
   - [AvgConfidenceROVER](algorithms/AvgConfidenceROVER.md): vote share and average confidence.
   - [MaxConfidenceROVER](algorithms/MaxConfidenceROVER.md): vote share and maximum confidence.
   - [SCTKROVER](algorithms/SCTKROVER.md): the SCTK `rover` methods.
   - [WeightedROVER](algorithms/WeightedROVER.md): frequency vote with source weights.
   - [MinRiskROVER](algorithms/MinRiskROVER.md): lowest expected edit distance.
   - [CrowdKitROVER](algorithms/CrowdKitROVER.md): the ROVER of Crowd-Kit, with weights and minimum risk.
   - [SplitMergeROVER](algorithms/SplitMergeROVER.md): the Crowd-Kit vote with a repair of split and merged words.
