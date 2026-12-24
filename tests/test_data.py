import pandas as pd

from src.data.make_dataset import add_synthetic_price, load_sales


def test_synthetic_price():
    df = pd.DataFrame(
        {
            "family": ["GROCERY I", "GROCERY I", "UNKNOWN"],
            "store_nbr": [1, 1, 1],
            "onpromotion": [0, 3, 0],
        }
    )
    price = add_synthetic_price(df, {"GROCERY I": 10.0}, 5.0, 0.15, (1.0, 1.0), seed=42)["price"]
    assert price.tolist() == [10.0, 8.5, 5.0]


def test_load_sales_merges_sources(tmp_path):
    files = {
        "train.csv": "id,date,store_nbr,family,sales,onpromotion\n"
        "1,2016-01-01,1,DAIRY,5,0\n2,2016-01-02,1,DAIRY,6,1\n",
        "stores.csv": "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,A,1\n",
        "oil.csv": "date,dcoilwtico\n2016-01-01,\n2016-01-02,50\n",
        "holidays_events.csv": "date,type,locale\n2016-01-01,Holiday,National\n",
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content)

    df = load_sales(tmp_path)

    assert df["city"].tolist() == ["Quito", "Quito"]
    assert df["dcoilwtico"].tolist() == [50, 50]
    assert df["is_holiday"].tolist() == [True, False]
