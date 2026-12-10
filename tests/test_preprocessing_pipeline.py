"""Integration tests for preprocessing pipelines."""

import joblib
import numpy as np
import pytest

from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.preprocessing import RAW_FEATURES

from src.preprocessing_pipeline import (
    build_preprocessing_pipeline
)

@pytest.mark.parametrize(
    "feature_set,expected_steps",
    [
        (
            "baseline",
            [
                "cleaner",
                "column_transformer"
            ]
        ),
        (
            "enhanced",
            [
                "cleaner",
                "feature_engineer",
                "column_transformer"
            ]
        )
    ]
)
def test_pipeline_structure(
    feature_set,
    expected_steps
):

    pipeline = build_preprocessing_pipeline(
        feature_set=feature_set
    )

    assert list(
        pipeline.named_steps.keys()
    ) == expected_steps


def test_invalid_feature_set():

    with pytest.raises(
        ValueError,
        match="feature_set"
    ):

        build_preprocessing_pipeline(
            feature_set="invalid"
        )


@pytest.mark.parametrize(
    "feature_set",
    ["baseline", "enhanced"]
)
@pytest.mark.parametrize(
    "scale_numerical",
    [True, False]
)
def test_pipeline_output(
    sample_customers,
    feature_set,
    scale_numerical
):

    pipeline = build_preprocessing_pipeline(
        feature_set=feature_set,
        scale_numerical=scale_numerical
    )

    result = pipeline.fit_transform(
        sample_customers
    )

    feature_names = (
        pipeline.get_feature_names_out()
    )

    assert result.shape[0] == 3

    assert result.shape[1] == len(
        feature_names
    )

    assert np.isfinite(result).all()

    assert len(feature_names) == len(
        set(feature_names)
    )


@pytest.mark.parametrize(
    "feature_set",
    ["baseline", "enhanced"]
)
def test_single_customer_consistency(
    sample_customers,
    feature_set
):

    pipeline = build_preprocessing_pipeline(
        feature_set=feature_set
    )

    batch_output = pipeline.fit_transform(
        sample_customers
    )

    single_output = pipeline.transform(
        sample_customers.iloc[[0]]
    )

    np.testing.assert_allclose(
        single_output,
        batch_output[[0]],
        atol=1e-10
    )


def test_unseen_payment_method(
    sample_customers
):

    pipeline = build_preprocessing_pipeline(
        feature_set="enhanced"
    )

    pipeline.fit(sample_customers)

    new_customer = (
        sample_customers.iloc[[0]].copy()
    )

    new_customer["PaymentMethod"] = (
        "Mobile Wallet"
    )

    result = pipeline.transform(
        new_customer
    )

    feature_names = (
        pipeline.get_feature_names_out()
    )

    payment_indices = [
        index
        for index, name in enumerate(feature_names)
        if name.startswith("PaymentMethod_")
    ]

    assert len(payment_indices) > 0

    assert np.all(
        result[:, payment_indices] == 0
    )

    assert np.isfinite(result).all()


def test_pipeline_cloning(
    sample_customers
):

    pipeline = build_preprocessing_pipeline(
        feature_set="enhanced"
    )

    pipeline.fit(sample_customers)

    cloned_pipeline = clone(pipeline)

    assert cloned_pipeline is not pipeline

    assert not hasattr(
        cloned_pipeline.named_steps["cleaner"],
        "feature_names_in_"
    )

    with pytest.raises(NotFittedError):

        cloned_pipeline.transform(
            sample_customers
        )


def test_pipeline_column_reordering(
    sample_customers
):

    pipeline = build_preprocessing_pipeline(
        feature_set="enhanced"
    )

    original_output = pipeline.fit_transform(
        sample_customers
    )

    reordered_data = sample_customers[
        RAW_FEATURES[::-1]
    ]

    reordered_output = pipeline.transform(
        reordered_data
    )

    np.testing.assert_allclose(
        original_output,
        reordered_output
    )


def test_inference_does_not_refit(
    sample_customers
):

    pipeline = build_preprocessing_pipeline(
        feature_set="enhanced"
    )

    pipeline.fit(sample_customers)

    scaler = (
        pipeline.named_steps["column_transformer"]
        .named_transformers_["numerical"]
    )

    encoder = (
        pipeline.named_steps["column_transformer"]
        .named_transformers_["categorical"]
    )

    original_means = scaler.mean_.copy()

    original_categories = [
        categories.copy()
        for categories in encoder.categories_
    ]

    new_customer = (
        sample_customers.iloc[[0]].copy()
    )

    new_customer["MonthlyCharges"] = 110.0

    new_customer["PaymentMethod"] = (
        "Mobile Wallet"
    )

    pipeline.transform(new_customer)

    np.testing.assert_array_equal(
        scaler.mean_,
        original_means
    )

    for before, after in zip(
        original_categories,
        encoder.categories_
    ):

        np.testing.assert_array_equal(
            before,
            after
        )


@pytest.mark.parametrize(
    "feature_set",
    ["baseline", "enhanced"]
)
def test_pipeline_serialization(
    sample_customers,
    feature_set,
    tmp_path
):

    pipeline = build_preprocessing_pipeline(
        feature_set=feature_set
    )

    pipeline.fit(sample_customers)

    original_output = pipeline.transform(
        sample_customers
    )

    model_path = (
        tmp_path / "preprocessing.joblib"
    )

    joblib.dump(
        pipeline,
        model_path
    )

    restored_pipeline = joblib.load(
        model_path
    )

    restored_output = (
        restored_pipeline.transform(
            sample_customers
        )
    )

    np.testing.assert_allclose(
        original_output,
        restored_output,
        atol=1e-10
    )

    np.testing.assert_array_equal(
        pipeline.get_feature_names_out(),
        restored_pipeline.get_feature_names_out()
    )


