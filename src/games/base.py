"""Common interface for adapters; adapters never fill missing observations."""
import pandas as pd

class GameAdapter:
    game_name = ""
    def adapt(self, source: pd.DataFrame, column_map: dict[str,str] | None = None) -> pd.DataFrame:
        if "game" not in source.columns:
            raise ValueError("Source records need an explicit game field.")
        selected=source[source["game"].astype(str).str.casefold()==self.game_name.casefold()].copy()
        if selected.empty:
            raise ValueError(f"No {self.game_name} source rows found; no data was fabricated.")
        mapping=column_map or {}
        collisions={target for target in mapping.values() if target in selected.columns and target not in mapping}
        if collisions: raise ValueError(f"Adapter mapping would overwrite common columns: {', '.join(sorted(collisions))}")
        # Only rename source-present columns; absent measurements remain absent.
        present={source_name:target for source_name,target in mapping.items() if source_name in selected.columns}
        return selected.rename(columns=present)
