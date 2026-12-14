import React from 'react';
import NumericButton from './NumericButton';
import OperationButton from './OperationButton';
import SpecialButton from './SpecialButton';

const Keypad = ({ 
  onDigitInput,
  onDotInput,
  onClearAll,
  onDeleteLast,
  onOperation,
  onEquals 
}) => {
  const digits = [7, 8, 9, 4, 5, 6, 1, 2, 3];
  
  return (
    <div className="grid grid-cols-4 gap-3">
      {/* Row 1 */}
      <SpecialButton label="C" onClick={onClearAll} />
      <SpecialButton label="DEL" onClick={onDeleteLast} />
      <OperationButton operation="÷" onClick={() => onOperation('÷')} />
      <OperationButton operation="×" onClick={() => onOperation('×')} />
      
      {/* Row 2 */}
      {digits.map(digit => (
        <NumericButton key={digit} digit={digit} onClick={() => onDigitInput(ddigit)} />
      ))}
      
      {/* Row 3 */}
      <OperationButton operation="-" onClick={() => onOperation('-')} />
      <NumericButton digit="0" onClick={() => onDigitInput(0)} />
      <OperationButton operation="+" onClick={() => onOperation('+')} />
      <button 
        className="bg-green-500 hover:bg-green-600 text-white font-bold py-4 px-6 rounded-lg transition duration-150 ease-in-out transform hover:scale-105 active:scale-95"
        onClick={onEquals}
      >
        =
      </button>
    </div>
  );
};

export default Keypad;