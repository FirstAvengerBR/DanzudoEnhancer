using System;
using System.Collections.Generic;

namespace DanzudoEnhancer.Core.Models;

/// <summary>
/// Bounded generic Undo/Redo history stack with consecutive-state deduplication.
/// </summary>
public sealed class UndoRedoStack<T>
{
    private readonly List<T> _history = new();
    private readonly int _maxCapacity;
    private int _index = -1;

    public UndoRedoStack(int maxCapacity = 50)
    {
        _maxCapacity = Math.Max(2, maxCapacity);
    }

    public int Count => _history.Count;
    public bool CanUndo => _index > 0;
    public bool CanRedo => _index >= 0 && _index < _history.Count - 1;
    public T? Current => _index >= 0 && _index < _history.Count ? _history[_index] : default;

    public void Reset(T initialState)
    {
        _history.Clear();
        _history.Add(initialState);
        _index = 0;
    }

    public bool Push(T state)
    {
        if (_index >= 0 && EqualityComparer<T>.Default.Equals(_history[_index], state))
            return false;

        // Discard redo branch if we pushed after an undo
        if (_index < _history.Count - 1)
        {
            _history.RemoveRange(_index + 1, _history.Count - (_index + 1));
        }

        _history.Add(state);
        if (_history.Count > _maxCapacity)
        {
            _history.RemoveAt(0);
        }

        _index = _history.Count - 1;
        return true;
    }

    public T? Undo()
    {
        if (!CanUndo) return Current;
        _index--;
        return _history[_index];
    }

    public T? Redo()
    {
        if (!CanRedo) return Current;
        _index++;
        return _history[_index];
    }
}
