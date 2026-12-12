"""Seeded predictions pinned to the current local release artifacts.

The catalogue replacements are not required to exist on the live Hub while a
release candidate is being prepared, so this suite loads ``clocks/weights``
directly and runs the same feature-check and model-prediction boundary used by
the public prediction path.
"""

import numpy as np
import pandas as pd
import pytest

import pyaging as pya
from pyaging.predict._pred_utils import check_features_in_adata, predict_ages_with_model
from tests.helpers import RecordingLogger, load_local_clock

pytestmark = pytest.mark.full_catalog

# tage and tagemortality are absent by construction, not by oversight. This suite
# feeds each clock a seeded random frame through the prediction pipeline, and the two
# cohort-relative clocks read that frame as raw RNA-seq counts to be filtered,
# mapped to mouse Entrez IDs and centred across the cohort -- so a random frame in
# the shared feature space is not an input they can score. Their equivalent pinning
# lives in test_boundary_gold_standard.py, which drives the model directly, and in
# tests/integration/test_tage_end_to_end.py, which pins the whole predict path.
gold_standard_dict = {
    "altumage": 91.64974762567451,
    "bitage": -76.70067243278027,
    "camilloh3k27ac": 50.757604725814055,
    "camilloh3k27me3": 36.20102332363592,
    "camilloh3k36me3": 40.17217801103032,
    "camilloh3k4me1": 40.26368976549848,
    "camilloh3k4me3": 27.711115262670287,
    "camilloh3k9ac": 46.66535426835552,
    "camilloh3k9me3": 6.612750512447683,
    "camillopanhistone": 2.146781771450619,
    "dnamphenoage": 63.10154239200543,
    "dnamtl": 9.07691691297123,
    "dunedinpace": -0.577754455730024,
    "encen100": 95.49185533418279,
    "encen40": 187.44117300005095,
    "grimage": 164.54404170150434,
    "grimage2": 137.76422699444927,
    "han": 12.533388348095244,
    "hannum": 175.93778868867986,
    "horvath2013": 235.83086467856762,
    "hrsinchphenoage": 103.64211418815094,
    "knight": -7.487121676241699,
    "leecontrol": 26.58806000858972,
    "leerefinedrobust": 37.44614151848086,
    "leerobust": 44.31004892623993,
    "lin": 34.312932944532704,
    "mammalian1": 25.700587981338234,
    "mammalian2": 2.7572620018239404,
    "mammalian3": 107.24767140561077,
    "mammalianblood2": 22.069842591638746,
    "mammalianblood3": -0.06566936993738942,
    "mammalianfemale": 0.41548384625720686,
    "mammalianlifespan": 0.12008702433972934,
    "mammalianskin2": 28.911325755269115,
    "mammalianskin3": 17.45229968406876,
    "meer": 32.79787462061331,
    "ocampoatac1": 30.036040356764108,
    "ocampoatac2": 38.427697586227694,
    "pcdnamtl": 6.688874995049472,
    "pcgrimage": 102.19417671572069,
    "pchannum": 110.44589881232716,
    "pchorvath2013": 41.555737395108835,
    "pcphenoage": 72.51714752302486,
    "pcskinandblood": 55.508428118217466,
    "pedbe": 17.21305957842493,
    "petkovich": 24.47996061655825,
    "phenoage": -71.86620954103074,
    "replitali": 50.474831849988306,
    "skinandblood": 96.74201122126377,
    "stubbs": 1.7329077738158296,
    "thompson": 164.57995856164365,
    "zhangblup": 78.76779185124363,
    "zhangen": 37.404900683228966,
    "zhangmortality": 0.5328181639052751,
    "dnamfitage": 161.47495365307145,
    "yingcausage": 215.0064060768347,
    "yingadaptage": 356.8140135481125,
    "yingdamage": -189.11174474228665,
    "stoch": 78.28466713247654,
    "stocz": -15.56824861851183,
    "stocp": -58.42251920513783,
    "stemtoc": 2.060230880575066,
    "epitoc1": 0.8689615831989005,
    "retroelementagev1": 134.32624064439986,
    "retroelementagev2": 40.44206689011526,
    "intrinclock": 124.50218453687145,
    "abec": -24.04017599466161,
    "eabec": -44.1718908106879,
    "cabec": -16.863146060081597,
    "pipekelasticnet": 1.4376007301368392,
    "pipekfilteredh": 74.78906480372714,
    "pipekretrainedh": 119.84931527375123,
    "grimage2adm": 835.0431052901524,
    "grimage2b2m": 4249653.789837368,
    "grimage2cystatinc": 1740949.6051196898,
    "grimage2gdf15": -1581.925298853549,
    "grimage2leptin": 27911.184858624976,
    "grimage2packyrs": 111.58036863505646,
    "grimage2pai1": -80515.68285896096,
    "grimage2timp1": 20804.937333281927,
    "grimage2loga1c": 1.537083052058008,
    "grimage2logcrp": -4.207680335391776,
    "dnamfitagegait": 1.6244355601726839,
    "dnamfitagegrip": 18.156017023565305,
    "dnamfitagevo2max": 24.758115337489876,
    "cpgptgrimage3": -61.534670670311925,
    "cpgptpcgrimage3": -121.7127507600637,
    "dnamic": 0.983959048260018,
    "ensembleagestatic": 4.7854141849046865,
    "ensembleagestatictop": -5.717685114114133,
    "systemsage": 116.45061212777607,
    "systemsageblood": 212.0760962892949,
    "systemsagebrain": 265.0911463779384,
    "systemsageinflammation": 72.38152927351939,
    "systemsageheart": 112.41540077369537,
    "systemsagehormone": 29.842685509658825,
    "systemsageimmune": 235.5471945556336,
    "systemsagekidney": 107.58328797203875,
    "systemsageliver": 144.65174239112775,
    "systemsagelung": 204.23111481802312,
    "systemsagemetabolic": 105.43023855307393,
    "systemsagemusculoskeletal": 69.09098794604859,
    "pasta": 3.050087900826841,
    "reg": 60.17675805692815,
    "epitoc2": 4837.847907217374,
    "mccartneybmi": 0.998985219632331,
    "mccartneyeducation": 0.9999861181974369,
    "mccartneytotalcholesterol": 0.9994929037509266,
    "mccartneyhdlcholesterol": 0.9999999143730596,
    "mccartneyldlcholesterol": 0.9998271694770385,
    "mccartneybodyfat": 1.0,
    "mccartneysmoking": 9.906249510436743,
    "xchrom": 38.05098042067456,
    "ychrom": -6.075059948470426,
    "deconvolutebloodepicneutrophil": 0.2500978736255932,
    "deconvolutebloodepicnkcell": 0.38683246318536707,
    "deconvolutebloodepicbcell": 0.2713142987343499,
    "deconvolutebloodepiccd4tcell": 0.0917553644546899,
    "deconvolutebloodepiccd8tcell": 0.0,
    "deconvolutebloodepicmonocyte": 0.0,
    "twelvecelldeconvolutebloodepicbas": 0.0,
    "twelvecelldeconvolutebloodepicbmem": 0.05141855344225582,
    "twelvecelldeconvolutebloodepicbnv": 0.0,
    "twelvecelldeconvolutebloodepiccd4mem": 0.547397085736536,
    "twelvecelldeconvolutebloodepiccd4nv": 0.0,
    "twelvecelldeconvolutebloodepiccd8mem": 0.0,
    "twelvecelldeconvolutebloodepiccd8nv": 0.0,
    "twelvecelldeconvolutebloodepiceos": 0.0,
    "twelvecelldeconvolutebloodepicmono": 0.0,
    "twelvecelldeconvolutebloodepicneu": 0.0,
    "twelvecelldeconvolutebloodepicnk": 0.0,
    "twelvecelldeconvolutebloodepictreg": 0.40118436082120823,
    "pastamouse": -7.475920699153628,
    "hypoclock": 0.1214244021444516,
    "vidalbralo": 29.879813711513982,
    "mccartneyalcohol": 10.78588414613259,
    "weidner": 41.06074836829099,
    "mccartneytotalhdlratio": 32.984729571953274,
    "mccartneywhr": 1.1218314555284703,
    "compil6": 1.1177975974490548,
    "neusin": 195.0073050324,
    "gliasin": 177.62585618779352,
    "hep": 145.12812556580056,
    "ctsliver": 89.50531697880089,
    "ensembleagehumanmouse": 1.6255471597614426,
    "epicga": 39.28254035607375,
    "stemtocvitro": 2.08938964493979,
    "epicmithyper": 0.8013780174906733,
    "epicmithypo": 0.12232840182624483,
    "epitoc3": 6036.50729078819,
    "dnamfili": -0.47936597050222507,
    "dnamstress": -37.00345163675274,
    "cellpopage": 3.761365793015564,
    "senchronoage": 399.5595192301462,
    "sencultureage": 405.75683464300323,
    "senmortalityage": -7.715342155944831,
    "garagnani": 0.9967141530112327,
    "bocklandt": 0.9967141530112327,
    "dunedinpoam38": 0.3184681403863986,
    "mayne": 2.652175689438291,
    "bohlin": 31.449760157650534,
    "replitalinorm": 0.28032705060815033,
    "corticalclock": 234.08860785262925,
    "depressionbarbu": 14.33949010804578,
    "reedbmi": 0.25574557502738204,
    "downsyndrome": 5.293935464197727,
    "prostatecancerkirby": -12.77332759601045,
    "hepatoxu": 19.02168183977656,
    "wu": -0.0832988874550269,
    "cvdwesterman": 0.5851586882600522,
    "adbahadosingh": 0.13657811448936055,
    "kdmage": 50.1544854808129,
    "homeostaticdysregulation": 7.483602152825977,
    "phenoagesaopaulo": 18.401865240846007,
    "linage2": 41.668947619228355,
}


# These clocks have no reference vector. Since 0.6.0 an absent CpG uses
# the packaged beta median when available. Their default predictions above
# were computed independently from the 0.5.7 weights, summing the intercept
# and coefficient products with the seeded observations and those medians,
# followed by each clock's output transform. Keep the original zero-filled
# predictions too: an explicit zero is an observation, never a missing CpG.
explicit_zero_gold = {
    "dnamphenoage": 57.21316697460426,
    "dnamtl": 9.242968475534473,
    "encen100": 81.21861575842387,
    "encen40": 201.6772630773458,
    "han": 5.024133336358977,
    "hannum": 136.00991163552106,
    "hrsinchphenoage": 133.77982661541225,
    "leecontrol": 22.28467579012336,
    "leerefinedrobust": 39.912822644527836,
    "leerobust": 41.973395885931495,
    "lin": 10.991036388334347,
    "pedbe": 5.947250020578089,
    "replitali": 94.8332866338199,
    "skinandblood": 104.75113267297903,
    "zhangmortality": 2.8135717975793475,
    "yingcausage": 195.3013578758023,
    "yingadaptage": 173.48314231920278,
    "yingdamage": -53.509282005508,
    "stoch": 136.48186449945413,
    "stocz": -21.238430415750855,
    "stocp": -48.95705647484499,
    "retroelementagev1": 144.2884653588903,
    "retroelementagev2": 53.802897567351465,
    "intrinclock": 132.97353886880327,
    "abec": -36.241164710581,
    "eabec": -54.4381527028459,
    "cabec": -34.146991088056744,
    "pipekelasticnet": 0.1071644892949235,
    "pipekfilteredh": 71.05087341780687,
    "pipekretrainedh": 110.69986199628808,
    "dnamic": 0.953789180822855,
    "mccartneybmi": 0.9999999254114595,
    "mccartneyeducation": 0.9999999999999991,
    "mccartneytotalcholesterol": 0.9999999971597888,
    "mccartneyhdlcholesterol": 0.9999999999999702,
    "mccartneyldlcholesterol": 0.999999999583403,
    "mccartneybodyfat": 1.0,
    "mccartneysmoking": 22.796868560477932,
    "vidalbralo": 59.85404155007132,
    "mccartneyalcohol": 43.91987104784621,
    "weidner": 3.1136104024943734,
    "mccartneytotalhdlratio": 56.434422495764025,
    "mccartneywhr": 2.4627336180946062,
    "compil6": 0.7193142129390948,
    "neusin": 199.8046790805833,
    "gliasin": 184.82862667559112,
    "hep": 149.92087248470966,
    "ctsliver": 107.1110186916904,
    "epicga": 38.54624678112676,
    "dnamfili": -0.3502088431427517,
    "dnamstress": -25.04337071176504,
    "cellpopage": 3.5238776914709335,
    "senchronoage": 503.58636774801926,
    "sencultureage": 476.04490235536286,
    "senmortalityage": 4.497838344644176,
    "dunedinpoam38": -0.6489813887331162,
    "mayne": -44.98738606903137,
    "bohlin": 30.68511271070039,
    "replitalinorm": 21.267746083492682,
    "reedbmi": 0.1820651169572712,
    "downsyndrome": 7.113409134826435,
    "prostatecancerkirby": -1.7091649019734394,
    "hepatoxu": 24.711353159897975,
    "wu": -0.0831811425679023,
    "cvdwesterman": 0.5282845773841061,
    "adbahadosingh": 0.16751476786659578,
}


@pytest.mark.parametrize("clock_name", gold_standard_dict)
def test_all_clocks(clock_name):
    prediction = _seeded_prediction(clock_name)
    assert prediction == pytest.approx(gold_standard_dict[clock_name], abs=0.01, rel=0)


@pytest.mark.parametrize("clock_name", explicit_zero_gold)
def test_explicit_zeros_are_not_substituted(clock_name):
    prediction = _seeded_prediction(clock_name, explicit_zeros=True)
    assert prediction == pytest.approx(explicit_zero_gold[clock_name], abs=0.01, rel=0)


def _seeded_prediction(clock_name, *, explicit_zeros=False):
    logger = RecordingLogger()
    clock = load_local_clock(clock_name).double().eval()
    partial_clock_features = clock.features[
        0 : max(1, len(clock.features) * 2 // 3)
    ]  # 1/3 dropout to simulate missing features (keep >=1 for tiny clocks)
    rng = np.random.RandomState(42)
    random_df = pd.DataFrame(
        np.abs(rng.normal(loc=0.5, scale=1, size=(1, len(partial_clock_features)))),
        columns=partial_clock_features,
    )
    # Required covariates are never substituted, so supply any the dropout removed
    # at the value the pinned predictions were computed with: the reference, else 0.
    for position, feature in enumerate(clock.features):
        if feature in {"age", "female"} and feature not in random_df.columns:
            random_df[feature] = 0.0 if clock.reference_values is None else float(clock.reference_values[position])
    if explicit_zeros:
        random_df = random_df.reindex(columns=clock.features, fill_value=0.0)
    adata = pya.pp.df_to_adata(random_df, imputer_strategy="constant", verbose=False)
    check_features_in_adata(adata, clock, logger)
    if explicit_zeros:
        # Some logistic outputs saturate even with the wrong substitutions.
        np.testing.assert_array_equal(adata.obsm[f"X_{clock_name}"], random_df.to_numpy())
    predictions = predict_ages_with_model(adata, clock, "cpu", 1024, logger)
    return predictions.item()
