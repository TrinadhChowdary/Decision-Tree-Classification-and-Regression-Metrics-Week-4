
from regression_metrics import calculate_regression_metrics
from pathlib import Path
from contextlib import redirect_stdout
import io


def run_test(test_name, test_function):
    try:
        test_function()
        print(f"PASSED: {test_name}")
    except Exception as error:
        print(f"FAILED: {test_name} - {error}")


# Test 1: Empty input
def test_empty_input():
    try:
        calculate_regression_metrics([], [])
    except ValueError:
        return
    raise AssertionError("Expected ValueError for empty input")


# Test 2: Single value
def test_single_value():
    result = calculate_regression_metrics([10], [10])

    assert result["MAE"] == 0
    assert result["MSE"] == 0
    assert result["RMSE"] == 0


# Test 3: All zero values
def test_zero_values():
    result = calculate_regression_metrics([0, 0, 0], [0, 0, 0])

    assert result["MAE"] == 0
    assert result["MSE"] == 0
    assert result["RMSE"] == 0


# Test 4: Negative values
def test_negative_values():
    result = calculate_regression_metrics(
        [-10, -20, -30],
        [-10, -20, -30]
    )

    assert result["MAE"] == 0
    assert result["MSE"] == 0
    assert result["RMSE"] == 0


# Test 5: Duplicate values
def test_duplicate_values():
    result = calculate_regression_metrics(
        [10, 10, 20, 20],
        [10, 10, 20, 20]
    )

    assert result["MAE"] == 0
    assert result["MSE"] == 0
    assert result["RMSE"] == 0


# Test 6: Different input lengths
def test_mismatched_lengths():
    try:
        calculate_regression_metrics([10, 20, 30], [10, 20])
    except ValueError:
        return
    raise AssertionError("Expected ValueError for different lengths")


# Test 7: Invalid NaN value
def test_nan_values():
    try:
        calculate_regression_metrics([10, float("nan")], [10, 20])
    except ValueError:
        return
    raise AssertionError("Expected ValueError for NaN input")


# Run all tests
def main():
    print("BOUNDARY TEST RESULTS")
    print("---------------------")

    run_test("Empty input", test_empty_input)
    run_test("Single value", test_single_value)
    run_test("Zero values", test_zero_values)
    run_test("Negative values", test_negative_values)
    run_test("Duplicate values", test_duplicate_values)
    run_test("Mismatched input lengths", test_mismatched_lengths)
    run_test("NaN values", test_nan_values)


if __name__ == "__main__":
    output_folder = Path(__file__).resolve().parent / "Outputs"
    output_folder.mkdir(exist_ok=True)

    output_file = output_folder / "boundary_test_results.txt"

    buffer = io.StringIO()

    with redirect_stdout(buffer):
        main()

    results = buffer.getvalue()

    print(results)

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(results)

    print(f"Results saved to: {output_file}")
