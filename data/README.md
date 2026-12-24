# Input data

Bobby ships **no data files**. Everything in this folder except this file is ignored by git: put your
own inputs here (or anywhere else, and give the path in the forecast JSON).

| input | needed for | format |
|---|---|---|
| noise curves | probes with `"noise": {"method": "file"}` (e.g. CMB lensing) | `.npz` whose entries are dictionaries, one per `block`: `{"T-T": N_ell, "E-E": ..., "phi-phi": ...}`; arrays indexed by ℓ (set `first_ell` if they start higher). Alternatives that need no file: `shot`, `shape`, `white`, `constant`, `zero` |
| n(z) | grids with tabulated redshift bins | text: `z, n_1(z), ..., n_N(z)`. Not needed for the analytic Euclid n(z) of the survey presets `euclid_ilic2022` and `euclid_analytic_10` |
| IA luminosity table | grids with `galaxies.ia_luminosity: true` | `ia/scaledmeanlum-E2Sa.dat`, two columns: z, ⟨L⟩/L\*(z) |
| SSC kernels | `ssc.s_method` `pyssc` or `spaceborne` | a folder with `kernels*.npy` (rows: CMB lensing, then the N lensing bins, then the N clustering bins; columns: z), `keys*.npy` (the 2N+1 row names) and `z.npy` |
| SSC responses | the same | `.npz`, one array per spectrum pair (`WL1-GC3`, `kCMB-WL2`, ...): R_ℓ = d ln C_ℓ / dδ_b, starting at ℓ = 2 |
| Spaceborne config | `ssc.s_method: "spaceborne_full"` | a Spaceborne `.yaml` (`ssc.spaceborne_config`), with the same bins as the grid |
| supernovae | supernova probes | the public DES-SN5YR or Pantheon+ release, or your own redshifts and covariance (`survey: "custom"`) |
