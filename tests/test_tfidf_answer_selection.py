from processing.tfidf_generator import (
    calculate_weighted_query_coverage,
    extract_faq_pairs,
    extract_heading_sections,
    extract_table_blocks,
    select_best_candidate,
)


def make_candidate(
    answer,
    score,
    coverage,
    length=100,
    heading_score=0.0,
    heading_coverage=0.0,
    method="PARAGRAPH",
):
    return {
        "answer": answer,
        "score": score,
        "coverage": coverage,
        "heading_score": heading_score,
        "heading_coverage": heading_coverage,
        "length": length,
        "method": method,
    }


def test_selects_more_complete_candidate_over_stronger_partial_match():
    incomplete = make_candidate(
        "Partial answer",
        score=0.92,
        coverage=0.50,
    )
    complete = make_candidate(
        "Complete answer",
        score=0.80,
        coverage=1.0,
    )

    assert select_best_candidate([incomplete, complete]) is complete


def test_uses_relevance_score_when_query_coverage_is_equal():
    lower_score = make_candidate(
        "Lower-scoring answer",
        score=0.70,
        coverage=1.0,
    )
    higher_score = make_candidate(
        "Higher-scoring answer",
        score=0.90,
        coverage=1.0,
    )

    assert select_best_candidate([lower_score, higher_score]) is higher_score


def test_prefers_faq_answer_over_a_short_matching_line():
    first_line = make_candidate(
        "The policy is valid for one year.",
        score=0.95,
        coverage=1.0,
    )
    full_answer = make_candidate(
        "The policy is valid for one year.\n"
        "It must be renewed before the due date.\n"
        "No grace period is available.",
        score=0.70,
        coverage=1.0,
        heading_score=0.9,
        heading_coverage=1.0,
        method="FAQ",
    )

    assert select_best_candidate([first_line, full_answer]) is full_answer


def test_prefers_matching_faq_over_broad_parent_section():
    broad_section = make_candidate(
        "FAQs about motor insurance, including unrelated answers.\n"
        "a. Unrelated item\nb. Another unrelated item\n"
        "c. A third unrelated item",
        score=0.485,
        coverage=1.0,
        heading_score=0.1,
        heading_coverage=0.0,
        method="HEADING_SECTION",
    )
    matching_faq = make_candidate(
        "The kit must be endorsed in the policy.",
        score=0.47,
        coverage=0.59,
        heading_score=1.0,
        heading_coverage=1.0,
        method="FAQ",
    )

    assert select_best_candidate([broad_section, matching_faq]) is matching_faq


def test_list_completeness_tiebreaker_requires_similar_heading_match():
    short_answer = make_candidate(
        "The policy covers these items.",
        score=0.80,
        coverage=1.0,
        heading_score=1.0,
        heading_coverage=1.0,
    )
    complete_list = make_candidate(
        "a. First item\nb. Second item",
        score=0.78,
        coverage=1.0,
        heading_score=1.0,
        heading_coverage=1.0,
    )

    assert select_best_candidate([short_answer, complete_list]) is complete_list


def test_extracts_full_answer_with_ans_label():
    text = (
        "Q. What is the policy period?\n"
        "Ans. The policy is valid for one year.\n"
        "It must be renewed before the due date.\n"
        "No grace period is available.\n"
        "Q. What is the next question?\n"
        "Ans. Another answer."
    )

    pairs = extract_faq_pairs(text)

    assert pairs[0]["answer"] == (
        "The policy is valid for one year.\n"
        "It must be renewed before the due date.\n"
        "No grace period is available."
    )


def test_heading_section_keeps_wrapped_colon_line_and_following_list():
    text = (
        "Intro text                         • What Motor Insurance covers:\n"
        "The damages to the vehicle due to the following\n"
        "perils are usually covered under the OD section of the\n"
        "vehicle.                 Motor Insurance policy:\n"
        "a. Fire, Explosion, Self-Ignition, Lightning\n"
        "b. Burglary, Housebreaking, Theft\n"
        "• What Motor Insurance excludes:\n"
        "The following contingencies are excluded."
    )

    section = next(
        section
        for section in extract_heading_sections(text)
        if section["heading"] == "What Motor Insurance covers"
    )

    assert "Motor Insurance policy:" in section["text"]
    assert "a. Fire, Explosion, Self-Ignition, Lightning" in section["text"]
    assert "b. Burglary, Housebreaking, Theft" in section["text"]
    assert "What Motor Insurance excludes" not in section["text"]


def test_heading_section_keeps_lowercase_colon_continuation():
    text = (
        "• What Motor Insurance excludes:\n"
        "The following contingencies are usually excluded\n"
        "under the Motor Insurance Policy:\n"
        "• Not having a valid Driving License\n"
        "• Under influence of intoxicating liquor or drugs\n"
        "• Accident beyond geographical limits\n"
        "• Basis of Sum Insured:\n"
        "Own Damage is based on vehicle value."
    )

    section = next(
        section
        for section in extract_heading_sections(text)
        if section["heading"] == "What Motor Insurance excludes"
    )

    assert "under the Motor Insurance Policy:" in section["text"]
    assert "Not having a valid Driving License" in section["text"]
    assert "Accident beyond geographical limits" in section["text"]
    assert "Basis of Sum Insured" not in section["text"]


def test_heading_section_keeps_wrapped_types_description():
    text = (
        "• Types of Motor Insurance cover:\n"
        "Broadly there are two types of insurance policies\n"
        "that offer motor insurance cover:\n"
        "a. Liability Only Policy (Statutory requirement)\n"
        "b. Package Policy (Liability Only Policy + Damage to vehicle)\n"
        "• What Motor Insurance excludes:\n"
        "The following contingencies are excluded."
    )

    section = next(
        section
        for section in extract_heading_sections(text)
        if section["heading"] == "Types of Motor Insurance cover"
    )

    assert "that offer motor insurance cover:" in section["text"]
    assert "a. Liability Only Policy" in section["text"]
    assert "b. Package Policy" in section["text"]
    assert "What Motor Insurance excludes" not in section["text"]


def test_extract_table_block_groups_rows_separated_by_blank_lines():
    text = (
        "Grievances\n\n"
        "Acknowledge a grievance                       3 days\n\n"
        "Resolve a grievance                           15 days\n\n"
        "5. If you have a grievance:"
    )

    block = next(
        block
        for block in extract_table_blocks(text)
        if "Acknowledge a grievance" in block["text"]
    )

    assert block["heading"] == "Grievances"
    assert "Resolve a grievance" in block["text"]
    assert "15 days" in block["text"]


def test_extract_table_block_keeps_title_and_wrapped_rows():
    text = (
        "Policyholder Servicing Turnaround Times\n"
        "as prescribed by IRDA\n\n"
        "Service                              Maximum\n"
        "Turn Around Time\n\n"
        "General\n\n"
        "Processing of Proposal and Communication        15 days\n"
        "of decisions including requirements/issue\n"
        "of Policy /Cancellations\n\n"
        "Grievances\n\n"
        "Acknowledge a grievance                       3 days\n\n"
        "Resolve a grievance                           15 days\n\n"
        "5. If you have a grievance:"
    )

    block = next(
        block
        for block in extract_table_blocks(text)
        if "Resolve a grievance" in block["text"]
    )

    assert "Policyholder Servicing Turnaround Times" in block["heading"]
    assert "Processing of Proposal and Communication" in block["text"]
    assert "Resolve a grievance" in block["text"]


def test_table_block_does_not_treat_sentence_as_its_title():
    text = (
        "The premium is due on time. No insurer offers a grace period.\n\n"
        "Service                              Maximum time\n\n"
        "Resolve a grievance                           15 days\n\n"
        "5. If you have a grievance:"
    )

    block = next(
        block
        for block in extract_table_blocks(text)
        if "Resolve a grievance" in block["text"]
    )

    assert block["heading"] == ""


def test_relevant_table_candidate_beats_unrelated_faq():
    broad_faq = make_candidate(
        "A large FAQ passage that includes many common terms.",
        score=0.6,
        coverage=0.9,
        heading_score=0.0,
        heading_coverage=0.0,
        method="HEADING_SECTION",
    )
    table = make_candidate(
        "Grievances\nAcknowledge a grievance 3 days\n"
        "Resolve a grievance 15 days",
        score=0.3,
        coverage=0.5,
        method="TABLE_BLOCK",
    )

    assert select_best_candidate([broad_faq, table]) is table


def test_table_coverage_matches_common_word_forms():
    coverage = calculate_weighted_query_coverage(
        "What are grievance resolution timelines?",
        "Grievances\n"
        "Acknowledge a grievance 3 days\n"
        "Resolve a grievance 15 days\n"
        "Turn Around Times",
    )

    assert coverage == 1.0
