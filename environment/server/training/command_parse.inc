// Pure strict parser for RESET requests. It has no engine or episode side effects.
bool:training_parse_reset(const line[], &TrainingMode:mode, &scenario, &bool:customView,
	&Float:yaw, &Float:pitch)
{
	new token[5][TRAINING_TOKEN_MAX + 1], count;
	if (!training_split_tokens(line, token, count, 5) || count < 3 || count > 5)
		return false;
	if (!equal(token[0], "RESET"))
		return false;
	if (equal(token[1], "NORMAL")) mode = TrainingNormal;
	else if (equal(token[1], "HEAD")) mode = TrainingHead;
	else if (equal(token[1], "HEADX")) mode = TrainingHeadX;
	else return false;
	if (!training_parse_uint(token[2], scenario) || scenario > 12)
		return false;
	customView = count == 5;
	// Legacy NORMAL RESET has no custom-angle form; HEAD/HEADX do.
	if (customView && mode == TrainingNormal)
		return false;
	yaw = 0.0;
	pitch = 0.0;
	if (count == 4)
		return false;
	if (customView && (!training_parse_decimal(token[3], yaw)
		|| !training_parse_decimal(token[4], pitch)
		|| yaw < -30.0 || yaw > 30.0 || pitch < -30.0 || pitch > 30.0))
		return false;
	return true;
}

bool:training_split_tokens(const input[], tokens[][], &count, capacity)
{
	new length = strlen(input), start = 0;
	count = 0;
	if (length <= 0 || length > 128 || input[0] == ' ' || input[length - 1] == ' ')
		return false;
	for (new i = 0; i <= length; ++i)
	{
		if (input[i] == ' ' || input[i] == 0)
		{
			if (i == start || count >= capacity || i - start > TRAINING_TOKEN_MAX)
				return false;
			for (new j = start; j < i; ++j)
			{
				if (input[j] < 33 || input[j] > 126)
					return false;
				tokens[count][j - start] = input[j];
			}
			tokens[count][i - start] = 0;
			++count;
			start = i + 1;
		}
	}
	return true;
}

bool:training_parse_uint(const token[], &value)
{
	if (!token[0]) return false;
	value = 0;
	for (new i = 0; token[i]; ++i)
	{
		if (token[i] < '0' || token[i] > '9') return false;
		new digit = token[i] - '0';
		if (value > (TRAINING_ID_MAX - digit) / 10) return false;
		value = value * 10 + digit;
	}
	return true;
}

bool:training_parse_decimal(const token[], &Float:value)
{
	new i, bool:negative;
	if (token[0] == '-') { negative = true; i = 1; }
	if (!token[i]) return false;
	new integerPart, fractionPart, fractionDigits, bool:decimal;
	for (; token[i]; ++i)
	{
		new ch = token[i];
		if (ch == '.' && !decimal)
		{
			decimal = true;
			continue;
		}
		if (ch < '0' || ch > '9') return false;
		if (!decimal)
		{
			if (integerPart > 1000) return false;
			integerPart = integerPart * 10 + ch - '0';
		}
		else
		{
			if (++fractionDigits > 6) return false;
			fractionPart = fractionPart * 10 + ch - '0';
		}
	}
	if (decimal && !fractionDigits) return false;
	new Float:scale = 1.0;
	for (new j = 0; j < fractionDigits; ++j) scale *= 10.0;
	value = float(integerPart) + float(fractionPart) / scale;
	if (negative) value = -value;
	return true;
}
