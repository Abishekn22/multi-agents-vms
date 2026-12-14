import React from 'react';

const OperationButton = ({ operation, onClick, className = '' }) => {
  return (
    <button 
      className={`bg-orange-500 hover:bg-orange-600 text-white font-bold py-4 px-6 rounded-lg transition duration-150 ease-in-out transform hover:scale-105 active:scale-95 ${className}`}
      onClick={onClick}
    >
      {operation}
    </button>
  );
};

export default OperationButton;