
import json

from pathlib import Path
from datetime import datetime, timezone


# =========================================================
# CONFIGURATION
# =========================================================

HIGH_CONFIDENCE_THRESHOLD = 80.0
MEDIUM_CONFIDENCE_THRESHOLD = 50.0

DEFAULT_OUTPUT_DIR = Path("parsed_output/ocr_quality")


# =========================================================
# VALIDATION HELPERS
# =========================================================

def safe_float(value, default=-1.0):

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_ocr_data(input_path):

    input_path = Path(input_path)

    if not input_path.is_file():

        raise FileNotFoundError(
            f"OCR output not found: {input_path}"
        )

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            "OCR input must contain a JSON object."
        )

    if not isinstance(data.get("regions"), list):

        raise ValueError(
            "OCR input must contain a regions list."
        )

    return data


# =========================================================
# WORD CONFIDENCE ANALYSIS
# =========================================================

def analyze_word_confidence(words):

    high = []
    medium = []
    low = []
    unavailable = []

    for word in words:

        confidence = safe_float(
            word.get("confidence"),
            -1.0,
        )

        record = {
            "text": word.get("text", ""),
            "confidence": confidence,
            "pixel_bbox": word.get("pixel_bbox"),
            "page_bbox": word.get("page_bbox"),
        }

        if confidence < 0:

            unavailable.append(record)

        elif confidence >= HIGH_CONFIDENCE_THRESHOLD:

            high.append(record)

        elif confidence >= MEDIUM_CONFIDENCE_THRESHOLD:

            medium.append(record)

        else:

            low.append(record)

    valid_confidences = [
        safe_float(word.get("confidence"))
        for word in words
        if 0 <= safe_float(word.get("confidence")) <= 100
    ]

    average_confidence = (

        round(
            sum(valid_confidences) / len(valid_confidences),
            2,
        )

        if valid_confidences

        else None
    )

    return {

        "average_confidence": average_confidence,

        "high_confidence_count": len(high),

        "medium_confidence_count": len(medium),

        "low_confidence_count": len(low),

        "confidence_unavailable_count": len(unavailable),

        "high_confidence_words": high,

        "medium_confidence_words": medium,

        "low_confidence_words": low,

        "confidence_unavailable_words": unavailable,

    }


# =========================================================
# REGION QUALITY ANALYSIS
# =========================================================

def analyze_region_quality(region):

    words = region.get("words", [])

    if not isinstance(words, list):
        words = []

    confidence_analysis = analyze_word_confidence(
        words
    )

    word_count = len(words)

    average_confidence = confidence_analysis[
        "average_confidence"
    ]

    warnings = []

    recommendations = []

    if region.get("ocr_status") == "failed":

        quality_status = "ocr_failed"

        warnings.append(
            "OCR processing failed for this region."
        )

        recommendations.append(
            "Inspect the image crop and OCR error."
        )

    elif word_count == 0:

        quality_status = "no_text_detected"

        warnings.append(
            "No words were detected in this image region."
        )

        recommendations.append(
            "Check whether the region contains text, "
            "a diagram, a photograph, or a low-quality scan."
        )

    else:

        low_count = confidence_analysis[
            "low_confidence_count"
        ]

        unavailable_count = confidence_analysis[
            "confidence_unavailable_count"
        ]

        low_ratio = (
            low_count / word_count
        )

        unavailable_ratio = (
            unavailable_count / word_count
        )

        if (
            average_confidence is None
            or average_confidence < MEDIUM_CONFIDENCE_THRESHOLD
            or low_ratio >= 0.50
            or unavailable_ratio >= 0.50
        ):

            quality_status = "review_required"

            warnings.append(
                "OCR confidence is insufficient or "
                "too many words have low confidence."
            )

            recommendations.append(
                "Review the original image and consider "
                "a different OCR configuration."
            )

        elif (
            average_confidence < HIGH_CONFIDENCE_THRESHOLD
            or low_ratio > 0
        ):

            quality_status = "moderate_quality"

            warnings.append(
                "Some OCR words have moderate or low confidence."
            )

            recommendations.append(
                "Review low-confidence words before using "
                "the extracted text."
            )

        else:

            quality_status = "high_confidence"

            recommendations.append(
                "Retain OCR output and continue with "
                "cross-source validation."
            )

    return {

        "region_id": region.get("region_id"),

        "physical_page_number": region.get(
            "physical_page_number"
        ),

        "ocr_status": region.get("ocr_status"),

        "ocr_text": region.get("ocr_text", ""),

        "word_count": word_count,

        **confidence_analysis,

        "quality_status": quality_status,

        "warnings": warnings,

        "recommendations": recommendations,

        "original_error": region.get("error"),

    }


# =========================================================
# DOCUMENT QUALITY ANALYSIS
# =========================================================

def analyze_ocr_document(ocr_data):

    region_results = []

    for region in ocr_data["regions"]:

        if not isinstance(region, dict):
            continue

        result = analyze_region_quality(region)

        region_results.append(result)

    total_regions = len(region_results)

    status_counts = {}

    for result in region_results:

        status = result["quality_status"]

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

    total_words = sum(
        result["word_count"]
        for result in region_results
    )

    valid_confidences = [

        result["average_confidence"]

        for result in region_results

        if result["average_confidence"] is not None

    ]

    document_average_confidence = (

        round(
            sum(
                result["average_confidence"]
                * result["word_count"]
                for result in region_results
                if result["average_confidence"] is not None
            )
            /
            sum(
                result["word_count"]
                for result in region_results
                if result["average_confidence"] is not None
            ),
            2,
        )

        if valid_confidences
        and sum(
            result["word_count"]
            for result in region_results
            if result["average_confidence"] is not None
        ) > 0

        else None
    )

    return {

        "source_metadata": ocr_data.get(
            "source_metadata"
        ),

        "processing_stage": "ocr_quality_analysis",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "ocr_engine": ocr_data.get(
            "ocr_engine"
        ),

        "total_regions": total_regions,

        "total_words": total_words,

        "document_average_confidence": (
            document_average_confidence
        ),

        "quality_status_summary": status_counts,

        "regions": region_results,

    }


# =========================================================
# SAVE QUALITY REPORT
# =========================================================

def analyze_ocr_quality(
    input_path,
    output_path=None,
):

    input_path = Path(input_path)

    ocr_data = load_ocr_data(input_path)

    quality_report = analyze_ocr_document(
        ocr_data
    )

    if output_path is None:

        output_path = (
            DEFAULT_OUTPUT_DIR
            / f"{input_path.stem}_quality.json"
        )

    output_path = Path(output_path)

    if output_path.resolve() == input_path.resolve():

        raise ValueError(
            "Quality report cannot overwrite OCR input."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            quality_report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    return {

        "input_file": str(input_path),

        "output_file": str(output_path),

        "total_regions": quality_report["total_regions"],

        "total_words": quality_report["total_words"],

        "document_average_confidence": (
            quality_report["document_average_confidence"]
        ),

        "quality_status_summary": (
            quality_report["quality_status_summary"]
        ),

        "status": "completed",

    }
