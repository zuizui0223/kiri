# Korean external validation: frozen contrast-only
Run 51310257158 completed successfully; result artifact 17652849479. 58 South Korean stations, 2021 n=41,548 events=135; 2024 n=40,487 events=76. 36 eligible sites, 49/22 events. No Korea labels used for fitting. Japanese site minimum distance 94.6 km. Four fixed Japanese folds averaged, all individual folds improve contrast vs recalibrated raw AP and station MAE both years.
|year|model|AP|macro regional rho|MAE pp|
|---|---|---:|---:|---:|
|2021|raw|.041206|.021627|.430434|
|2021|recal_raw|.038870|.032381|.376161|
|2021|contrast|.060974|.341693|.302133|
|2024|raw|.043533|-.131570|.337334|
|2024|recal_raw|.037976|-.135271|.254581|
|2024|contrast|.052207|.042802|.198442|
Contrast vs recal raw stratified station 95% intervals: 2021 AP [.007271,.045553], macro rho [.002254,.561579], MAE [-.101732,-.047501]; 2024 AP [-.006284,.056082], macro rho [-.127936,.430629], MAE [-.086515,-.029697]. Scheduled-time sensitivity unchanged direction: AP .038334->.060346 and .037495->.052841, macro rho .017334->.311874 and -.131416->.039042, MAE .378145->.303237 and .257069->.197183. Contrast-only 2024 eligible subset AP .017078->.009406 (CI negative), macro rho -.207207->-.436513, MAE .245782->.161941. Within-site AP not improved. Timing-only pooled AP difference CI includes zero both years. No evidence local fog physics validated, though aggregate frequency correction transfers.
Critical feature contract mismatch: combined models in this run INVALID. Japanese frequency calibration used first record's static basin forecast probability, accidentally overwritten geometry column, then Korean inference used true geometry (different covariate scale). Do not interpret resulting ~23 pp MAE as model failure. Audit workflow 51312051782 replays actual historical feature and establishes separate correct geometry model using only Japan 2022; exploratory because Korean results already inspected. Prior reports calling legacy variable a broad terrain index are superseded for that component. Contrast-only and base models were unaffected. Keep contrast model as candidate, do not adopt until more independent network/year verification; not 90m pixel validation, not a direct horizontal-advection/lee comparator.
