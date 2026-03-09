import re
from alphagen_generic.operators import terminals

feature_dict = {}
constant_dict = {}
for index, value in enumerate(terminals):
    if "Constant" in value:
        constant_dict[value] = index
    else:
        feature_dict[value.lower()] = index

def parse_expression(expr):
    stack = []
    current = []
    i = 0

    while i < len(expr):
        if expr[i] == '(':
            stack.append(current)
            current = []
        elif expr[i] == ')':
            func = stack.pop()
            func_name = func.pop()
            if func_name in ["Ref", "Mean", "Sum", "Std", "Var", "Max", "Min", "Med", \
                                 "Mad", "Delta", "WMA", "EMA", "Cov", "Corr"]:
                if len(current) == 1:
                    if "." in current[0] or current[0].startswith('-'):
                        func.append(f"{func_name}{current[0]}")
                    else:
                        func.append([func_name, current[0]])
                elif len(current) == 2:
                    if isinstance(current[0],list) and isinstance(current[1],list):
                        func.append([func_name, current[0], current[1]])

                    elif isinstance(current[0],list):
                        if current[1].startswith('-') or current[1].isdigit():
                            func.append([f"{func_name}{current[1]}", current[0]])
                        else:
                            func.append([func_name, current[0], current[1]])

                    elif isinstance(current[1],list):
                        if current[0].startswith('-') or "." in current[0] or current[0].isdigit():
                            func.append([f"{func_name}{current[0]}",current[1]])
                        else:
                            func.append([func_name, current[0], current[1]])

                    elif current[1].startswith('-') or "." in current[1] or current[1].isdigit():
                        func.append([f"{func_name}{current[1]}", current[0]])
                    elif current[0].startswith('-') or "." in current[0] or current[1].isdigit():
                        func.append([f"{func_name}{current[1]}", current[0]])
                    else:
                        func.append([func_name, current[0], current[1]])
                else:
                    if func_name in ["Cov", "Corr"] and current[-1].isdigit():
                        func.append([f"{func_name}{current[-1]}", current[:-1]])
                    else:
                        func.append([func_name, current])
            else:
                func.append([func_name, current])
               
            current = func
        elif expr[i] == ',':
            pass
        else:
            start = i
            while i < len(expr) and expr[i] not in ['(', ')', ',']:
                i += 1
            token = expr[start:i]
            current.append(token)
            i -= 1
        i += 1

    return current

def transform_expressions(expressions):
    result = []
    for expr in expressions:
        expr = expr.replace("$","")
        for key, value in constant_dict.items():
            expr = expr.replace(key, str(value))
        parsed_expr = parse_expression(expr)
        flat_list = []

        def flatten(e):
            if isinstance(e, list):
                for item in e:
                    flatten(item)
            else:
                if e in feature_dict.keys():
                    e = feature_dict[e]
                flat_list.append(e)

        flatten(parsed_expr)
        
        result.append(flat_list)
    return result

if __name__ == "__main__":
    test = [
            # "Add(Constant(-0.5),Mul($airtemperature,Constant(-0.01)))",
            # "Add(Greater(Constant(24.0),$windspeed),Log($airpressure))",
            # "Div(Add(Constant(-2.0),$airpressure),Constant(-1.0))",
            # "Add(Constant(-6.0),Add($airpressure,Add($airtemperature,Sub($airtemperature,Div(Div($airpressure,Constant(12.0)),Constant(-0.5))))))",
            # "Abs(Add(Constant(-24.0),$airtemperature))",
            # "Div(Constant(2.0),Div(Greater($windspeed,Constant(1.0)),Add($airtemperature,Constant(-24.0))))",
            # "Log($airpressure)",
            # "Add(Constant(-0.01),$airtemperature)",
            "Sub($airtemperature,Cov(Ref($airtemperature,12),$airpressure,6))"
            "Div(Constant(-6.0),Div(Sub($airtemperature,$airpressure),Constant(2.0)))",
            "Add(Constant(2.0),Div(Sub(Add(Greater($windspeed,Constant(-0.5)),Add(Log($airtemperature),Constant(0.01))),Mul(Sub($airtemperature,Constant(2.0)),Constant(-12.0))),Constant(-24.0)))",
            "Max(Max(Max(Min(Med(airtemperature,1),24),24),24),24)"
    ]

    result = transform_expressions(test)
    for i, v in enumerate(result):
        print(test[i])
        print(v)

    expected_result = [
        ["Add-0.5", "Mul-0.01", "x1"],
        ["Add", "Greater24.0", "x2", "Log", "x3"],
        ["Div-1.0", "Add-2.0", "x2"]
    ]
    print(f'{result == expected_result}')
