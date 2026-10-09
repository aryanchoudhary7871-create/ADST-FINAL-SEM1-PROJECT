"""Conservative numeric/date normalization that preserves unknowns as missing."""
import pandas as pd

def clean_numeric(frame, columns):
    result=frame.copy()
    for name in columns:
        if name in result:
            result[name]=pd.to_numeric(result[name],errors="coerce")
            result.loc[result[name]<0,name]=pd.NA
    return result

def parse_match_dates(matches):
    result=matches.copy()
    if "date" in result: result["date"]=pd.to_datetime(result["date"],errors="coerce",utc=True)
    return result
