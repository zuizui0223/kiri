# Wind path follow-up

Freeze the 25,598 reversed comparisons from WIND_FLIP. Main test among actual switches: does the larger 10 km upwind rise identify the low liquid side on each date (average both dates, ties half), and is accuracy higher than when looking downwind? Also compare average of two perpendicular directions. Aggregate equally by cell within date pair then by date pair. Date delete-one jackknife as before. All reversed comparisons, regional halves, stricter turns and other distances are diagnostics.

Use local 10 m ERA5 wind held constant and patch mean elevation minus the lowest sampled upstream terrain (floor zero), five-point terrain mean at each distance. Moisture sensitivity clips rise minus 125 m per K of local dewpoint depression at zero. This is only an approximate threshold. Same cell moisture cannot distinguish the two sides directly. No model fitting or product change.
