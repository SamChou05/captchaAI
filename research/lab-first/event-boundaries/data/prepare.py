"""Join published validation annotations and two specialists by source video ID."""

import json
import pickle
from pathlib import Path


class Load(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in [
            ("numpy.core.multiarray", "scalar"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
            ("collections", "OrderedDict"),
        ]:
            return super().find_class(m, n)
        raise ValueError((m, n))


def load(path):
    with open(path, "rb") as f:
        return Load(f).load()


BENIGN = """air_drumming arranging_flowers assembling_computer baking_cookies balloon_blowing
beatboxing blowing_leaves blowing_out_candles bookbinding bowling
breading_or_breadcrumbing breakdancing brush_painting building_cabinet
building_shed busking catching_or_throwing_baseball catching_or_throwing_frisbee
catching_or_throwing_softball changing_wheel checking_tires clapping
clay_pottery_making cleaning_floor cleaning_pool cleaning_shoes cleaning_windows
contact_juggling cooking_chicken cooking_egg cooking_sausages country_line_dancing
cutting_pineapple cutting_watermelon dancing_ballet dancing_charleston
dancing_macarena decorating_the_christmas_tree digging disc_golfing doing_laundry
drawing dribbling_basketball drumming_fingers dunking_basketball feeding_birds
feeding_fish feeding_goats finger_snapping flipping_pancake flying_kite
folding_clothes folding_napkins folding_paper frying_vegetables golf_chipping
golf_driving golf_putting grooming_dog grooming_horse hopscotch hula_hooping
ice_skating ironing juggling_balls juggling_soccer_ball knitting laying_bricks
making_a_cake making_a_sandwich making_bed making_jewelry making_pizza
making_snowman making_sushi making_tea mopping_floor moving_furniture mowing_lawn
opening_present peeling_apples peeling_potatoes petting_cat picking_fruit
planting_trees plastering playing_accordion playing_badminton playing_bagpipes
playing_basketball playing_bass_guitar playing_cards playing_cello playing_chess
playing_clarinet playing_cricket playing_cymbals playing_didgeridoo playing_drums
playing_flute playing_guitar playing_harmonica playing_harp playing_keyboard
playing_monopoly playing_organ playing_piano playing_recorder playing_saxophone
playing_tennis playing_trombone playing_trumpet playing_ukulele playing_violin
playing_volleyball playing_xylophone presenting_weather_forecast pushing_cart
reading_book reading_newspaper recording_music riding_a_bike ripping_paper
robot_dancing rock_scissors_paper roller_skating sailing sanding_floor
scrambling_eggs setting_table sharpening_pencil shining_shoes shooting_basketball
shoveling_snow shuffling_cards skipping_rope strumming_guitar sweeping_floor
swing_dancing tap_dancing tapping_guitar tapping_pen throwing_ball tossing_coin
tossing_salad training_dog tying_bow_tie tying_knot_(not_on_a_tie) tying_tie
unboxing using_computer walking_the_dog washing_dishes washing_hands
watering_plants weaving_basket wrapping_present writing"""
CATEGORIES = set(BENIGN.split())
GT = "DiffGEBD-main/data/k400_mr345_val_min_change_duration0.3.pkl"
EXCLUDED = {
    "RUaFUkncgac",
    "iE1c5S_c5wY",
    "m6RF5r3I8dA",
}  # Shipping labels visible on packages.


def main():
    gt, raw, ddm = (load(i) for i in (GT, "raw.pkl", "ddm.pkl"))
    csn = load("csn.pkl")
    mirror = json.loads(Path("blobs.json").read_text())
    videos = {
        i["rfilename"].split("/")[-1]: i["rfilename"]
        for i in mirror["siblings"]
        if i["rfilename"].endswith(".mp4")
    }
    avail = {}
    n = 0
    with Path("clips.tmp").open("w") as f, Path("efficient.tmp").open("w") as c:
        for uid in sorted(gt.keys() & ddm.keys()):
            g, d = gt[uid], ddm[uid]
            category, name = g["path_video"].split("/")
            if category not in CATEGORIES or uid in EXCLUDED:
                continue
            assert name[:11] == uid and raw[uid]["path_video"] == g["path_video"]
            traces = raw[uid]["substages_timestamps"]
            assert len(traces) == len(g["substages_timestamps"]) >= 3
            times = [(i - 1) / g["fps"] for i in d["frame_idx"]]
            assert len(times) == len(d["scores"])
            if (
                name in videos
                and uid in csn
                and max(csn[uid]["frame_idx"]) == g["num_frames"]
            ):
                avail[uid] = videos[name]
            result = {
                "id": uid,
                "category": category,
                "filename": name,
                "duration": g["video_duration"],
                "fps": g["fps"],
                "num_frames": int(g["num_frames"]),
                "boundaries": g["substages_timestamps"],
                "raw": traces,
                "ddm_times": times,
                "ddm_scores": d["scores"],
                "consistency": g["f1_consis_avg"],
            }
            print(json.dumps(result, allow_nan=False), file=f)
            if uid in csn:
                indices = csn[uid]["frame_idx"]
                scores = csn[uid]["scores"][0]
                assert len(scores) == len(indices) == 100
                out = {
                    "id": uid,
                    "times": [(x - 1) / g["fps"] for x in indices],
                    "scores": scores,
                    "frame_count_match": g["num_frames"] == max(indices),
                }
                print(json.dumps(out, allow_nan=False), file=c)
            n += 1
    Path("clips.tmp").replace("clips.jsonl")
    Path("efficient.tmp").replace("efficient.jsonl")
    Path("available.json").write_text(json.dumps(avail, indent=2))
    print(n, len(avail))


if __name__ == "__main__":
    main()
