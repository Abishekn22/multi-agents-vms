import React from 'react';

const NumericButton = ({ digit, onClick, className = '' }) => {
  return (
    <button 
      className={`bg-gray-200 hover:bg-gray-300 text-black font-bold py-4 px-6 rounded-lg transition duration-150 ease-in-out transform hover:scale-105 active:scale-95 ${className}`}
      onClick={onClick}
    >
      {digit}
    </button>
  );
};

export default NumericButton;