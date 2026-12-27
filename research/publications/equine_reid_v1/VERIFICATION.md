# Release preparation verification

- Source archive: SHA-256 verified against the author's receipt; 72/72 indexed files matched both size and digest.
- HAF original manifest and pair protocol hashes matched the original LoFTR experiment; 88 unique images, 22 disjoint videos, 11 IDs and 1,936 distinct query-gallery pairs.
- Recomputed all three fusion score vectors from the standardized linear configurations, with absolute tolerance 2e-6.
- Reconstructed seed-42 adapted HAF embeddings from the checkpoint's raw float32 tensor storage (without unpickling); maximum absolute discrepancy 7.886875871832011e-08.
- Numerical development score export generated from the verified original development embeddings; paths replaced with new sample pseudonyms. Neither source photos nor private development embeddings are distributed.
- Recomputed verification (24 rows), retrieval (4), score distributions (48), fusion contributions (32), shortlist sweep (132), query outcomes (10,560) and MegaDescriptor metric rows (4). All compared equal to archived reference tables within 2e-6 absolute and 1e-8 relative tolerance; discrete counts agree exactly.
- Both main and MegaDescriptor paired identity-block bootstrap outputs matched archived references to 1e-10 numeric tolerance, 5,000 replicates per cohort.
- Recomputed five-seed summaries from recorded results (not new training).
- No additional neural inference, source identity verification, new label creation, or prospective unknown benchmark was performed.
