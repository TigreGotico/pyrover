# pyrover documentation

1. [Architecture contract](contract.md): the data model, the stage protocols and the fixed rules.
2. [Sources](sources.md): the sources that the algorithm pages cite.
3. [Performance](performance.md): speed and memory, and how to measure them.
4. Algorithms:
   - [ROVER](algorithms/ROVER.md): frequency vote.
   - [AvgConfidenceROVER](algorithms/AvgConfidenceROVER.md): vote share and average confidence.
   - [MaxConfidenceROVER](algorithms/MaxConfidenceROVER.md): vote share and maximum confidence.
   - [SCTKROVER](algorithms/SCTKROVER.md): the SCTK `rover` methods.
   - [WeightedROVER](algorithms/WeightedROVER.md): frequency vote with source weights.
   - [MinRiskROVER](algorithms/MinRiskROVER.md): lowest expected edit distance.
   - [CrowdKitROVER](algorithms/CrowdKitROVER.md): the ROVER of Crowd-Kit, with weights and minimum risk.
