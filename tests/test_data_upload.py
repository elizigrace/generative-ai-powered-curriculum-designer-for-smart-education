import io
import pandas as pd
import pytest
from services.data_service import read_upload

class Upload:
    def __init__(self,name,content): self.filename=name; self.file=io.BytesIO(content)
    def __getattr__(self,key): return getattr(self.file,key)

def test_csv_and_excel_upload():
    df=pd.DataFrame({"CLA 1":[60,120],"CLA 2":[70,70],"assignment score":[75,75],"attendance percentage":[90,90],"previous academic performance":[65,65]})
    raw=df.to_csv(index=False).encode()
    frame,stats=read_upload(Upload("scores.csv",raw))
    assert len(frame)==2 and stats["corrected_rows"]==1 and stats["invalid_rows"]==0
    stream=io.BytesIO(); df.iloc[:1].to_excel(stream,index=False)
    frame,stats=read_upload(Upload("scores.xlsx",stream.getvalue()))
    assert len(frame)==1

def test_missing_columns_and_empty_file():
    with pytest.raises(ValueError): read_upload(Upload("bad.csv",b"name\nAda\n"))
    with pytest.raises(Exception): read_upload(Upload("empty.csv",b""))

def test_user_mapping_and_partial_features():
    raw=b"midterm one,prior grade\n72,68\n"
    frame,stats=read_upload(Upload("partial.csv",raw),{"cla1":"midterm one","previous_score":"prior grade"})
    assert len(frame)==1 and frame.iloc[0]["cla1"]==72 and pd.isna(frame.iloc[0]["cla2"])
    assert stats["corrected_rows"]==1 and "cla2" in stats["missing_values"]
