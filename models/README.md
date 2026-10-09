# Per-game model artifacts

When source-attributed records are available and pass validation, `python train.py --game BGMI` writes model pipelines and evaluation to `models/bgmi/`. Other games use their own configuration slug. Each model pipeline includes its fitted imputer, scaler and categorical encoder. The included project contains no fitted model because no verified tournament dataset is loaded.
