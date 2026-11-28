# Module_Helpers.py
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de
# This module stores small general helper functions shared by ENUFFT cases.


# Write enough digits that saved tables recover the same floating-point value.
def format_float(value):
    return f"{float(value):.18e}"
