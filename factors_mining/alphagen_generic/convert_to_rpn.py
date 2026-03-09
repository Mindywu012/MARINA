import re

def tokenize_expression(expression):
    tokens = []
    current_token = []
    stack = 0
    
    for char in expression:
        if char == '(':
            current_token.append(char)
            stack += 1
        elif char == ')':
            if stack > 0:
                current_token.append(char)
            else:
                tokens.append(''.join(current_token))
                current_token = []
            stack -= 1
        elif char == ',':
            if stack > 0:
                current_token.append(char)
            else:
                tokens.append(''.join(current_token))
                current_token = []
        else:
            current_token.append(char)
    
    if current_token:
        tokens.append(''.join(current_token))

    return tokens

def parse_expression(expression):
    expression = expression.strip()
    if '(' not in expression:
        return [expression]
    
    operator_end = expression.index('(')
    operator = expression[:operator_end]
    operands = expression[operator_end + 1:-1]
    operand_tokens = tokenize_expression(operands)
    
    result = []
    for token in operand_tokens:
        result.extend(parse_expression(token.strip()))
    result.append(operator.strip())
    
    return result

def convert_expression_to_sequence(expression):
    expression = re.sub(r'Constant\((.*?)\)', r'\1', expression)
    sequence = []
    sequence.extend(parse_expression(expression))
    return sequence

if __name__ == "__main__":
    expression = "Sum(Add(5,$volume),2d)"
    sequence = convert_expression_to_sequence(expression)

    print(expression)
    print(sequence)

    expression = "WMA(Corr(Mad(Mean(airtemperature,2),24),WMA(Std(airpressure,6),1),1),1)"
    sequence = convert_expression_to_sequence(expression)

    print(sequence)

    expression = "Add(Greater(par,airpressure),Med(Constant(1.0),1))"
    sequence = convert_expression_to_sequence(expression)

    print(sequence)
