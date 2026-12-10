"""
src/pokedb/mega_forms.py（メガシンカのタイプ・特性・メガストーン）の単体テスト。
2026-12-10: メガストーン単位の表に変更（X/Y/Z を片方に固定しない）。
"""

from src.pokedb.mega_forms import (
    find_mega_form,
    get_mega_by_stone,
    get_mega_types,
    megas_for_species,
)


class TestGetMegaTypes:
    def test_charizard_needs_form_name(self):
        """リザードンは X/Y の2種類あるので、姿の名前が無ければ決めない。"""
        assert get_mega_types("リザードン") is None
        assert get_mega_types("リザードン", "メガリザードンX") == ["ほのお", "ドラゴン"]
        assert get_mega_types("リザードン", "メガリザードンY") == ["ほのお", "ひこう"]

    def test_single_mega_species(self):
        """メガシンカが1種類なら姿の名前が無くても決まる（タイプが変わる例）。"""
        assert get_mega_types("デンリュウ") == ["でんき", "ドラゴン"]

    def test_non_mega_pokemon_returns_none(self):
        assert get_mega_types("ピカチュウ") is None
        assert get_mega_types("存在しないポケモン12345") is None


class TestMegaStones:
    def test_stone_decides_x_y(self):
        assert get_mega_by_stone("ライチュウナイトＸ")["ability"] == "エレキメイカー"
        assert get_mega_by_stone("ライチュウナイトＹ")["ability"] == "ノーガード"
        # 半角の X でも引ける
        assert get_mega_by_stone("リザードナイトX")["mega"] == "メガリザードンX"
        assert get_mega_by_stone("いのちのたま") is None

    def test_z_forms(self):
        names = {e["mega"] for e in megas_for_species("ガブリアス")}
        assert names == {"メガガブリアス", "メガガブリアスZ"}
        assert get_mega_by_stone("ガブリアスナイトＺ")["ability"] == "ふゆう"

    def test_find_by_stone_must_match_species(self):
        assert find_mega_form("リザードン", stone="リザードナイトＹ")["ability"] == "ひでり"
        # ほかのポケモンのストーンは決め手にしない（X/Y を決められないので None）
        assert find_mega_form("リザードン", stone="ガブリアスナイト") is None

    def test_find_by_message_prefers_longer_name(self):
        """「メガルカリオZ」には「メガルカリオ」も含まれるので、長い名前を優先する。"""
        msg = "ルカリオはメガルカリオZにメガシンカした!"
        assert find_mega_form("ルカリオ", text=msg)["mega"] == "メガルカリオZ"
        assert find_mega_form("ルカリオ", text="ルカリオはメガルカリオにメガシンカした!")["mega"] == "メガルカリオ"
        assert find_mega_form("リザードン", text="リザードンはメガリザードンにメガシンカ") is None
