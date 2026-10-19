# CSCI 6379 Team 05: Possible Future Additions

None of these are part of the current plan. Add one only after the Oct 25 go/no-go is met, and only if the core results are on track. Ordered from cheapest to most work.

## For the poster (if time allows)

### 1. Imagery as a road inventory
Train small probes that predict the CRIS roadway fields (lanes, speed limit, median, intersection type) from the image embeddings alone.
- **Why:** answers a question DOTs care about: can imagery fill in missing or outdated roadway inventory? It also strengthens the RQ2 finding.
- **Cost:** a few lines of code on top of RQ2. Uses embeddings that already exist.
- **Owner:** B, using A's embeddings.

### 2. Better imagery for 2019 crashes
2019 crashes currently use 2020 photos taken after the crash, because the 2018 Texas imagery service returned blank tiles for most of the Valley. Check whether another source (USDA or NOAA archives) has complete 2018 coverage.
- **Why:** removes a known limitation.
- **Cost:** small if a source exists. Rerun the download for about 26,000 crashes.
- **Owner:** A.

## For a conference paper (after the poster)

### 3. Cross-region test
Train on the Rio Grande Valley and test on another region, such as Austin, Laredo or Corpus Christi.
- **Why:** the most convincing evidence that the model learns road features and not local quirks. Turns the Austin idea into a strength.
- **Cost:** a new CRIS export, image download and feature build for the second region.
- **Owner:** shared.

### 4. Release the matched dataset
Crash records joined to image tiles, with the spatial split, as a public benchmark.
- **Why:** dataset releases count as contributions at many venues, and border regions are underrepresented in crash research.
- **Cost:** documentation and packaging. Check CRIS and NAIP terms for redistribution first.
- **Owner:** shared.

### 5. Historical trauma designations
The trauma list is current as of October 2026, but crashes span 2019 to 2023. Request past designation lists from Texas DSHS so each crash uses the facilities that existed at the time.
- **Why:** removes a second known limitation.
- **Cost:** depends on whether DSHS keeps archives.
- **Owner:** B.

### 6. Road network and traffic volume features
Add a road graph (OpenStreetMap) with TxDOT traffic counts on each segment, closer to the Zhang et al. (2025) setup.
- **Why:** lets us compare against graph-based methods, and traffic volume is a strong severity factor that imagery cannot see.
- **Cost:** high. Building the graph and matching crashes to segments is a project of its own.
- **Owner:** shared.

## Done

### Systematic literature review (Orlando, October 2026)
No prior study found that is as specific as ours (imagery for the severity of individual crashes, beyond the crash report). The novelty claim stands.
- **To do before a paper submission:** write down the databases searched, the search terms and the date, and keep the list of closest papers found. A paper's related work section is stronger when it can state how the search was done, and the search should be rerun right before submitting in case something new appears.

## Related documents
- `SOTA_BASELINES.md`: state-of-the-art comparisons, including the MTSL-RoadRisk benchmark.
