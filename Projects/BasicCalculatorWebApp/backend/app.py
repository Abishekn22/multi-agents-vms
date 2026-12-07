# BasicCalculatorWebApp Backend Entrypoint
import os
from flask import Flask, request, jsonify
database = 'mongodb://localhost:27017/basic-calculator'
app = Flask(__name__)

# Initialize MongoDB connection
# (Implementation details omitted for brevity)

@app.route('/api/calculate', methods=['POST'])
def calculate()
    data = request.json
    operand1 = float(data.get('operand1'))
    operand2 = float(data.get('operand2'))
    operator = data.get('operator')

    if not operator in ['+', '-', '*', '/']:
        return jsonify(error='Invalid operator'), 400

    try:
        result = None
        if operator == '+':
            result = operand1 + operand2
        elif operator == '-':
            result = operand1 - operand2
        elif operator == '*':
            result = operand1 * operand2
        elif operator == '/':
            if operand2 == 0:
                return jsonify(error='Division by zero'), 400
            result = operand1 / operand2
        
        # Store result in database
        # (Implementation details omitted for brevity)
        return jsonify(result=result), 200
    except ValueError:
        return jsonify(error='Invalid input'), 400

@app.route('/api/history', methods=['GET'])
def history()
    id = request.args.get('id')
    # Query MongoDB for history entries with given ID
    # (Implementation details omitted for brevity)
    return jsonify(history=[]) if not id else jsonify(history=[{}])

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=int(os.getenv('PORT', 5000)))