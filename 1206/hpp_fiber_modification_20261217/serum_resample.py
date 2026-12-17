"""Re-estimate the SERUM interaction and conditional indirect contrasts."""
from refit_joint import run


if __name__ == "__main__":
    run(__file__,serum=True)
