# Backend API Server
const express = require('express');
const router = express.Router();

// Mock database for demonstration (replace with real MongoDB in production)
const operations = [];

router.post('/api/calculate', (req, res) => {
  const { operand1, operand2, operator } = req.body;

  // Input validation
  if (!operand1 || !operand2 || !operator) {
    return res.status(400).json({ error: 'Missing operands or operator' });
  }

  // Operation logic
  let result;
  switch (operator) {
    case '+':
      result = operand1 + operand2;
      break;
    case '-':
      result = operand1 - operand2;
      break;
    case '*':
      result = operand1 * operand2;
      break;
    case '/':
      if (operand2 === 0) {
        return res.status(400).json({ error: 'Division by zero' });
      }
      result = operand1 / operand2;
      break;
    default:
      return res.status(400).json({ error: 'Invalid operator' });
  }

  // Store operation in mock database
  operations.push({ _id: Date.now(), operand1, operand2, operator, result });

  res.json({ result });
});

module.exports = router;