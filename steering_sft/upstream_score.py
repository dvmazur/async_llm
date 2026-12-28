"""Scoring functions from dvmazur/async_llm at 8f5c613, verbatim."""
import re


def boxed(text):
    start = text.rfind('\\boxed{')
    if start < 0:
        return None
    start += len('\\boxed{'); depth = 1
    for i in range(start,len(text)):
        depth += (text[i]=='{') - (text[i]=='}')
        if depth == 0:
            return text[start:i].strip()
    return None


def equivalent(predicted, target, choices=()):
    if predicted is None:
        return False
    def norm(value):
        value = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',str(value))
        value = value.strip().strip('$').strip()
        letter = value.strip('(). ')
        if len(letter)==1 and 'A'<=letter<='Z' and ord(letter)-65<len(choices):
            value = str(choices[ord(letter)-65])
        return re.sub(r'\s+','',value).casefold()
    if norm(predicted)==norm(target):
        return True
    if ';' in str(target):
        return {norm(v) for v in re.split('[;,]',predicted)} == {norm(v) for v in str(target).split(';')}
    # Symbolic equivalence is reserved for mathematical answers, not prose.
    if re.fullmatch(r'[\d\s.+*/^(){}\\_%-]+|\\frac[\d{}\\\s.+*/^-]+',str(target)):
        from math_verify import parse, verify
        return bool(verify(parse('$'+str(target)+'$'),parse('$'+predicted+'$')))
    return False
