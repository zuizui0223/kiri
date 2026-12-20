"""Frozen nested schedules, no observation-dependent time selection."""
import numpy as np
import pandas as pd
YEAR=2024
HOURS=(0,6,12,18)
def slots(months,days,hours):
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h) for m in months for d in days for h in hours])
ANNUAL16=slots((1,4,7,10),(1,),HOURS)
MONTHLY48=slots(range(1,13),(1,),HOURS)
WEEKLY192=slots(range(1,13),(1,8,15,22),HOURS)
WEEK168=slots((6,),range(1,8),range(24))
WEEK28=slots((6,),range(1,8),HOURS)
WEEK7_00=slots((6,),range(1,8),(0,))
WEEK7_12=slots((6,),range(1,8),(12,))
SCHEDULE=WEEKLY192.union(WEEK168).sort_values()
PERIODS={"quarterly16":ANNUAL16,"monthly48":MONTHLY48,"four_days_monthly192":WEEKLY192,
         "june_week_hourly168":WEEK168,"june_week_six_hourly28":WEEK28,
         "june_week_00UTC7":WEEK7_00,"june_week_12UTC7":WEEK7_12}
COMPARISONS=[("quarterly16","four_days_monthly192"),("monthly48","four_days_monthly192"),
             ("june_week_six_hourly28","june_week_hourly168"),
             ("june_week_00UTC7","june_week_hourly168"),("june_week_12UTC7","june_week_hourly168")]
def masks(times):
    t=pd.DatetimeIndex(times)
    if not t.equals(SCHEDULE):raise ValueError("unexpected full schedule")
    return {k:t.isin(v) for k,v in PERIODS.items()}
